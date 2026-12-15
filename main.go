package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"sync"
	"syscall"
	"time"
	"unicode/utf8"
	"unsafe"

	sherpa "github.com/k2-fsa/sherpa-onnx-go/sherpa_onnx"
	"golang.org/x/sys/unix"
)

const (
	sampleRate       = 16000
	defaultChunkMs   = 560
	defaultModelName = "sherpa-onnx-nemotron-speech-streaming-en-0.6b-560ms-int8-2026-04-25"
	evKey            = 0x01
	defaultKeyF13    = 183
)

type glossaryRule struct {
	re   *regexp.Regexp
	repl string
}

type keyEvent struct {
	pressed bool
}

type manifestEntry struct {
	AudioFilepath string  `json:"audio_filepath"`
	Duration      float64 `json:"duration"`
	Text          string  `json:"text"`
}

var manifestMu sync.Mutex

func logMsg(format string, args ...any) {
	fmt.Printf("[ape-ptt] "+format+"\n", args...)
}

func envOr(key, fallback string) string {
	if v := strings.TrimSpace(os.Getenv(key)); v != "" {
		return v
	}
	return fallback
}

func defaultModelDir() string {
	local := filepath.Join("models", defaultModelName)
	if _, err := os.Stat(local); err == nil {
		return local
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return local
	}
	return filepath.Join(home, ".local", "share", "ape-ptt", "models", defaultModelName)
}

func defaultGlossaryPath() string {
	if _, err := os.Stat("glossary.json"); err == nil {
		return "glossary.json"
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return "glossary.json"
	}
	return filepath.Join(home, ".config", "ape-ptt", "glossary.json")
}

func defaultDatasetDir() string {
	home, err := os.UserHomeDir()
	if err != nil {
		return ""
	}
	return filepath.Join(home, "voice-dataset")
}

func buildRecognizer(modelDir string, threads int) *sherpa.OnlineRecognizer {
	cfg := sherpa.OnlineRecognizerConfig{
		FeatConfig: sherpa.FeatureConfig{
			SampleRate: sampleRate,
			FeatureDim: 80,
		},
		ModelConfig: sherpa.OnlineModelConfig{
			Transducer: sherpa.OnlineTransducerModelConfig{
				Encoder: filepath.Join(modelDir, "encoder.int8.onnx"),
				Decoder: filepath.Join(modelDir, "decoder.int8.onnx"),
				Joiner:  filepath.Join(modelDir, "joiner.int8.onnx"),
			},
			Tokens:     filepath.Join(modelDir, "tokens.txt"),
			NumThreads: threads,
			Provider:   "cpu",
		},
		DecodingMethod: "greedy_search",
	}
	rec := sherpa.NewOnlineRecognizer(&cfg)
	if rec == nil {
		fmt.Fprintln(os.Stderr, "[ape-ptt] failed to initialize OnlineRecognizer")
		os.Exit(1)
	}
	return rec
}

func compileGlossaryRule(pattern, replacement string) glossaryRule {
	re := regexp.MustCompile(`(?i)\b` + regexp.QuoteMeta(strings.TrimSpace(pattern)) + `\b`)
	return glossaryRule{re: re, repl: replacement}
}

func loadGlossary(path string) []glossaryRule {
	if path == "" {
		return nil
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return nil
	}
	var raw map[string]string
	if err := json.Unmarshal(data, &raw); err != nil {
		logMsg("warning: failed to parse %s: %v", path, err)
		return nil
	}
	rules := make([]glossaryRule, 0, len(raw))
	for k, v := range raw {
		k = strings.TrimSpace(k)
		if k == "" {
			continue
		}
		rules = append(rules, compileGlossaryRule(k, v))
	}
	return rules
}

func applyGlossary(text string, rules []glossaryRule) string {
	out := text
	for _, r := range rules {
		out = r.re.ReplaceAllString(out, r.repl)
	}
	return out
}

type glossaryCache struct {
	path    string
	modTime time.Time
	rules   []glossaryRule
}

func (g *glossaryCache) get() []glossaryRule {
	if g.path == "" {
		return nil
	}
	info, err := os.Stat(g.path)
	if err != nil {
		return g.rules
	}
	if !info.ModTime().Equal(g.modTime) {
		g.rules = loadGlossary(g.path)
		g.modTime = info.ModTime()
		logMsg("Glossary reloaded (%d rules).", len(g.rules))
	}
	return g.rules
}

func pcmToFloat32(pcm []byte) []float32 {
	n := len(pcm) / 2
	out := make([]float32, n)
	for i := 0; i < n; i++ {
		s := int16(binary.LittleEndian.Uint16(pcm[i*2 : i*2+2]))
		out[i] = float32(s) / 32768.0
	}
	return out
}

func typeText(text string) {
	if text == "" {
		return
	}
	cmd := exec.Command("ydotool", "type", "-d", "2", "-H", "2", "-e", "0", "-f", "-")
	cmd.Stdin = strings.NewReader(text)
	_ = cmd.Run()
}

func sendBackspaces(count int) {
	if count <= 0 {
		return
	}
	args := make([]string, 0, 3+count*2)
	args = append(args, "key", "-d", "2")
	for i := 0; i < count; i++ {
		args = append(args, "14:1", "14:0")
	}
	_ = exec.Command("ydotool", args...).Run()
}

func computeDiff(prev, curr string) (int, string) {
	if prev == curr {
		return 0, ""
	}
	prevRunes := []rune(prev)
	currRunes := []rune(curr)
	limit := len(prevRunes)
	if len(currRunes) < limit {
		limit = len(currRunes)
	}
	lcp := 0
	for lcp < limit && prevRunes[lcp] == currRunes[lcp] {
		lcp++
	}
	return len(prevRunes) - lcp, string(currRunes[lcp:])
}

func typeDiff(prev, curr string) string {
	backspaces, delta := computeDiff(prev, curr)
	if backspaces > 0 {
		sendBackspaces(backspaces)
	}
	if delta != "" {
		typeText(delta)
	}
	return curr
}

func writeWavAndManifest(datasetDir string, pcm []byte, text string) error {
	if datasetDir == "" {
		return nil
	}
	clean := strings.TrimSpace(text)
	duration := float64(len(pcm)) / float64(sampleRate*2)
	if duration < 0.3 || clean == "" {
		return nil
	}
	clipsDir := filepath.Join(datasetDir, "clips")
	manifestPth := filepath.Join(datasetDir, "manifest.jsonl")
	if err := os.MkdirAll(clipsDir, 0o755); err != nil {
		return err
	}
	stamp := time.Now().Format("20060102_150405.000")
	stamp = strings.Replace(stamp, ".", "_", 1)
	wavPath := filepath.Join(clipsDir, stamp+".wav")

	var hdr [44]byte
	copy(hdr[0:4], "RIFF")
	binary.LittleEndian.PutUint32(hdr[4:8], uint32(36+len(pcm)))
	copy(hdr[8:12], "WAVE")
	copy(hdr[12:16], "fmt ")
	binary.LittleEndian.PutUint32(hdr[16:20], 16)
	binary.LittleEndian.PutUint16(hdr[20:22], 1) // PCM
	binary.LittleEndian.PutUint16(hdr[22:24], 1) // mono
	binary.LittleEndian.PutUint32(hdr[24:28], sampleRate)
	binary.LittleEndian.PutUint32(hdr[28:32], sampleRate*2)
	binary.LittleEndian.PutUint16(hdr[32:34], 2)  // block align
	binary.LittleEndian.PutUint16(hdr[34:36], 16) // bits per sample
	copy(hdr[36:40], "data")
	binary.LittleEndian.PutUint32(hdr[40:44], uint32(len(pcm)))

	f, err := os.Create(wavPath)
	if err != nil {
		return err
	}
	if _, err := f.Write(hdr[:]); err != nil {
		_ = f.Close()
		return err
	}
	if _, err := f.Write(pcm); err != nil {
		_ = f.Close()
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}

	line, err := json.Marshal(manifestEntry{
		AudioFilepath: wavPath,
		Duration:      float64(int(duration*1000+0.5)) / 1000.0,
		Text:          clean,
	})
	if err != nil {
		return err
	}
	manifestMu.Lock()
	defer manifestMu.Unlock()
	mf, err := os.OpenFile(manifestPth, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return err
	}
	defer mf.Close()
	_, err = mf.Write(append(line, '\n'))
	return err
}

func writeWavAndManifestAsync(datasetDir string, pcm []byte, text string) {
	if datasetDir == "" {
		return
	}
	clean := strings.TrimSpace(text)
	duration := float64(len(pcm)) / float64(sampleRate*2)
	if duration < 0.3 || clean == "" {
		return
	}
	go func() {
		if err := writeWavAndManifest(datasetDir, pcm, text); err != nil {
			logMsg("warning: dataset write failed: %v", err)
		}
	}()
}

type utteranceSession struct {
	rec         *sherpa.OnlineRecognizer
	stream      *sherpa.OnlineStream
	rules       []glossaryRule
	proc        PostProcessor
	audioSource string
	datasetDir  string
	chunkBytes  int
	cmd         *exec.Cmd
	stdout      io.ReadCloser
	stopCh      chan struct{}
	doneCh      chan struct{}
	pcmBuf      bytes.Buffer
	latestText  string
	typedText   string
}

func startUtterance(
	rec *sherpa.OnlineRecognizer,
	rules []glossaryRule,
	proc PostProcessor,
	audioSource string,
	datasetDir string,
	chunkBytes int,
) (*utteranceSession, error) {
	args := []string{
		"--format=s16le",
		fmt.Sprintf("--rate=%d", sampleRate),
		"--channels=1",
		"--latency-msec=20",
	}
	if audioSource != "" && audioSource != "default" {
		args = append([]string{"-d", audioSource}, args...)
	}
	cmd := exec.Command("parec", args...)
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	s := &utteranceSession{
		rec:         rec,
		stream:      sherpa.NewOnlineStream(rec),
		rules:       rules,
		proc:        proc,
		audioSource: audioSource,
		datasetDir:  datasetDir,
		chunkBytes:  chunkBytes,
		cmd:         cmd,
		stdout:      stdout,
		stopCh:      make(chan struct{}),
		doneCh:      make(chan struct{}),
	}
	go s.run()
	return s, nil
}

func (s *utteranceSession) decode(liveType bool) {
	for s.rec.IsReady(s.stream) {
		s.rec.Decode(s.stream)
	}
	res := s.rec.GetResult(s.stream)
	curr := applyGlossary(res.Text, s.rules)
	if !utf8.ValidString(curr) {
		return
	}
	s.latestText = curr
	if liveType {
		s.typedText = typeDiff(s.typedText, curr)
	}
}

func (s *utteranceSession) run() {
	defer close(s.doneCh)
	liveType := !s.proc.Enabled()
	buf := make([]byte, s.chunkBytes)
	for {
		select {
		case <-s.stopCh:
			return
		default:
		}
		n, err := io.ReadFull(s.stdout, buf)
		if n > 0 {
			usable := n - (n % 2)
			if usable > 0 {
				s.pcmBuf.Write(buf[:usable])
				s.stream.AcceptWaveform(sampleRate, pcmToFloat32(buf[:usable]))
				s.decode(liveType)
			}
		}
		if err != nil {
			return
		}
	}
}

func (s *utteranceSession) finish() {
	close(s.stopCh)
	if s.cmd.Process != nil {
		_ = s.cmd.Process.Signal(syscall.SIGTERM)
	}
	select {
	case <-s.doneCh:
	case <-time.After(2 * time.Second):
		if s.cmd.Process != nil {
			_ = s.cmd.Process.Kill()
		}
		<-s.doneCh
	}
	_ = s.cmd.Wait()

	s.stream.AcceptWaveform(sampleRate, make([]float32, sampleRate/2))
	s.stream.InputFinished()
	s.decode(!s.proc.Enabled())
	sherpa.DeleteOnlineStream(s.stream)

	finalText := s.latestText
	if s.proc.Enabled() && strings.TrimSpace(finalText) != "" {
		polished, err := s.proc.Process(context.Background(), finalText)
		if err != nil {
			logMsg("warning: llm post-process failed (using raw): %v", err)
		} else {
			finalText = polished
		}
		typeText(finalText + " ")
	} else if strings.TrimSpace(s.typedText) != "" {
		typeText(" ")
	}

	pcmCopy := append([]byte(nil), s.pcmBuf.Bytes()...)
	writeWavAndManifestAsync(s.datasetDir, pcmCopy, finalText)
}

func ioctlGetName(fd int) string {
	var buf [256]byte
	const req = (2 << 30) | (256 << 16) | ('E' << 8) | 0x06 // EVIOCGNAME(256)
	_, _, errno := unix.Syscall(unix.SYS_IOCTL, uintptr(fd), uintptr(req), uintptr(unsafe.Pointer(&buf[0])))
	if errno != 0 {
		return ""
	}
	if idx := bytes.IndexByte(buf[:], 0); idx >= 0 {
		return string(buf[:idx])
	}
	return string(buf[:])
}

func ioctlSupportsKey(fd int, keyCode int) bool {
	if keyCode < 0 || keyCode >= 96*8 {
		return false
	}
	var bits [96]byte
	const req = (2 << 30) | (96 << 16) | ('E' << 8) | (0x20 + evKey) // EVIOCGBIT(EV_KEY, 96)
	_, _, errno := unix.Syscall(unix.SYS_IOCTL, uintptr(fd), uintptr(req), uintptr(unsafe.Pointer(&bits[0])))
	if errno != 0 {
		return false
	}
	return (bits[keyCode/8] & (1 << (keyCode % 8))) != 0
}

func startInputWatcher(ctx context.Context, keyCode int, out chan<- keyEvent) func() {
	var mu sync.Mutex
	activeDevs := make(map[string]*os.File)

	scan := func() {
		paths, _ := filepath.Glob("/dev/input/event*")
		sort.Strings(paths)

		for _, p := range paths {
			mu.Lock()
			_, already := activeDevs[p]
			mu.Unlock()
			if already {
				continue
			}

			f, err := os.Open(p)
			if err != nil {
				continue
			}
			fd := int(f.Fd())
			name := ioctlGetName(fd)
			lower := strings.ToLower(name)
			if strings.Contains(lower, "ydotoold") || strings.Contains(lower, "ape-ptt") || !ioctlSupportsKey(fd, keyCode) {
				_ = f.Close()
				continue
			}

			mu.Lock()
			if ctx.Err() != nil {
				mu.Unlock()
				_ = f.Close()
				return
			}
			activeDevs[p] = f
			mu.Unlock()
			logMsg("Attached key=%d device: %s (%s)", keyCode, p, name)

			go func(path, devName string, devFile *os.File) {
				defer func() {
					mu.Lock()
					if cur, ok := activeDevs[path]; ok && cur == devFile {
						delete(activeDevs, path)
					}
					mu.Unlock()
					_ = devFile.Close()
					if ctx.Err() == nil {
						logMsg("Detached key=%d device: %s (%s)", keyCode, path, devName)
					}
				}()

				var evBuf [24]byte
				for {
					if ctx.Err() != nil {
						return
					}
					_, err := io.ReadFull(devFile, evBuf[:])
					if err != nil {
						return
					}
					evType := binary.LittleEndian.Uint16(evBuf[16:18])
					evCode := binary.LittleEndian.Uint16(evBuf[18:20])
					evVal := int32(binary.LittleEndian.Uint32(evBuf[20:24]))
					if evType != evKey || int(evCode) != keyCode {
						continue
					}
					if evVal == 1 {
						select {
						case out <- keyEvent{pressed: true}:
						case <-ctx.Done():
							return
						}
					} else if evVal == 0 {
						select {
						case out <- keyEvent{pressed: false}:
						case <-ctx.Done():
							return
						}
					}
				}
			}(p, name, f)
		}
	}

	scan()
	go func() {
		ticker := time.NewTicker(2 * time.Second)
		defer ticker.Stop()
		for {
			select {
			case <-ctx.Done():
				return
			case <-ticker.C:
				scan()
			}
		}
	}()

	return func() {
		mu.Lock()
		defer mu.Unlock()
		for p, f := range activeDevs {
			_ = f.Close()
			delete(activeDevs, p)
		}
	}
}

func runTestWav(rec *sherpa.OnlineRecognizer, rules []glossaryRule, proc PostProcessor, wavPath string) int {
	data, err := os.ReadFile(wavPath)
	if err != nil || len(data) < 44 {
		fmt.Fprintf(os.Stderr, "failed to read wav %s: %v\n", wavPath, err)
		return 1
	}
	pos := 12
	var pcm []byte
	for pos+8 <= len(data) {
		id := string(data[pos : pos+4])
		sz := int(binary.LittleEndian.Uint32(data[pos+4 : pos+8]))
		if id == "data" && pos+8+sz <= len(data) {
			pcm = data[pos+8 : pos+8+sz]
			break
		}
		pos += 8 + sz
	}
	if pcm == nil {
		pcm = data[44:]
	}
	sr := int(binary.LittleEndian.Uint32(data[24:28]))
	samples := pcmToFloat32(pcm)
	dur := float64(len(samples)) / float64(sr)

	stream := sherpa.NewOnlineStream(rec)
	defer sherpa.DeleteOnlineStream(stream)

	t0 := time.Now()
	stream.AcceptWaveform(sr, samples)
	stream.AcceptWaveform(sr, make([]float32, sr/2))
	stream.InputFinished()
	for rec.IsReady(stream) {
		rec.Decode(stream)
	}
	res := rec.GetResult(stream)
	elapsed := time.Since(t0).Seconds()
	text := applyGlossary(res.Text, rules)
	if proc.Enabled() && strings.TrimSpace(text) != "" {
		if polished, err := proc.Process(context.Background(), text); err == nil {
			text = polished
		} else {
			logMsg("warning: llm post-process failed: %v", err)
		}
	}
	fmt.Printf("text: %s\naudio=%.2fs elapsed=%.3fs rtf=%.3f\n", text, dur, elapsed, elapsed/dur)
	return 0
}

func main() {
	testWav := flag.String("test", "", "Transcribe a WAV file and exit")
	testLLM := flag.String("test-llm", "", "Send text to the configured LLM endpoint and exit")
	modelDirFlag := flag.String("model-dir", defaultModelDir(), "Path to sherpa-onnx model directory")
	audioSourceFlag := flag.String("audio-source", envOr("APE_PTT_AUDIO_SOURCE", "default"), "PulseAudio/PipeWire source name (or 'default')")
	glossaryFlag := flag.String("glossary", envOr("APE_PTT_GLOSSARY", defaultGlossaryPath()), "Path to glossary JSON (empty to disable)")
	datasetFlag := flag.String("dataset-dir", envOr("APE_PTT_DATASET_DIR", defaultDatasetDir()), "Directory for WAV + manifest.jsonl capture (empty to disable)")
	keyCodeFlag := flag.Int("key-code", defaultKeyF13, "Linux evdev key code for push-to-talk (183 = KEY_F13)")
	threadsFlag := flag.Int("threads", 4, "ONNX Runtime CPU threads")
	chunkMs := flag.Int("chunk-ms", defaultChunkMs, "Audio read chunk size in ms")

	llmURL := flag.String("llm-url", envOr("APE_PTT_LLM_URL", ""), "OpenAI-compatible base or /chat/completions URL (empty = live typing)")
	llmModel := flag.String("llm-model", envOr("APE_PTT_LLM_MODEL", ""), "Model name for the LLM endpoint")
	llmPrompt := flag.String("llm-prompt", envOr("APE_PTT_LLM_PROMPT", defaultLLMPrompt), "System prompt for LLM post-processing")
	llmTimeout := flag.Duration("llm-timeout", 5*time.Second, "Timeout for LLM post-processing request")
	flag.Parse()

	if *chunkMs < 40 {
		*chunkMs = 40
	}
	chunkBytes := ((sampleRate * (*chunkMs) / 1000) * 2) &^ 1

	proc := newPostProcessor(*llmURL, *llmModel, os.Getenv("APE_PTT_LLM_API_KEY"), *llmPrompt, *llmTimeout)
	if *testLLM != "" {
		if !proc.Enabled() {
			fmt.Fprintln(os.Stderr, "no LLM URL configured; pass --llm-url or set APE_PTT_LLM_URL")
			os.Exit(1)
		}
		t0 := time.Now()
		out, err := proc.Process(context.Background(), *testLLM)
		if err != nil {
			fmt.Fprintf(os.Stderr, "llm error (%dms): %v\n", time.Since(t0).Milliseconds(), err)
			os.Exit(1)
		}
		fmt.Printf("llm (%dms): %s\n", time.Since(t0).Milliseconds(), out)
		return
	}

	t0 := time.Now()
	glossary := &glossaryCache{path: *glossaryFlag}
	rules := glossary.get()

	rec := buildRecognizer(*modelDirFlag, *threadsFlag)
	defer sherpa.DeleteOnlineRecognizer(rec)
	logMsg(
		"Model loaded in %.2fs (model=%s, chunk=%dms, glossary=%d, llm=%v).",
		time.Since(t0).Seconds(),
		filepath.Base(*modelDirFlag),
		*chunkMs,
		len(rules),
		proc.Enabled(),
	)

	if *testWav != "" {
		os.Exit(runTestWav(rec, rules, proc, *testWav))
	}

	ctx, cancel := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer cancel()

	events := make(chan keyEvent, 16)
	cleanup := startInputWatcher(ctx, *keyCodeFlag, events)
	defer cleanup()

	var active *utteranceSession
	for {
		select {
		case <-ctx.Done():
			if active != nil {
				active.finish()
			}
			logMsg("Stopped.")
			return
		case ev := <-events:
			if ev.pressed && active == nil {
				sess, err := startUtterance(rec, rulesOrRefresh(glossary), proc, *audioSourceFlag, *datasetFlag, chunkBytes)
				if err != nil {
					logMsg("failed to start capture: %v", err)
					continue
				}
				active = sess
			} else if !ev.pressed && active != nil {
				active.finish()
				active = nil
			}
		}
	}
}

func rulesOrRefresh(g *glossaryCache) []glossaryRule {
	if g == nil {
		return nil
	}
	return g.get()
}
