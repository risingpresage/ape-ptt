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
	"os/signal"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"sync"
	"syscall"
	"time"
	"unicode/utf8"

	sherpa "github.com/k2-fsa/sherpa-onnx-go/sherpa_onnx"
)

const (
	sampleRate       = 16000
	defaultChunkMs   = 560
	maxDatasetBytes  = sampleRate * 2 * 300 // 5 minutes max per clip (9.6 MB)
	defaultModelName = "sherpa-onnx-nemotron-speech-streaming-en-0.6b-560ms-int8-2026-04-25"
	defaultPunctName = "sherpa-onnx-online-punct-en-2024-08-06"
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
	return filepath.Join(defaultModelBaseDir(), defaultModelName)
}

func defaultPunctDir() string {
	for _, candidate := range []string{
		filepath.Join("models", defaultPunctName),
		filepath.Join(defaultModelBaseDir(), defaultPunctName),
	} {
		if _, err := os.Stat(filepath.Join(candidate, "model.int8.onnx")); err == nil {
			return candidate
		}
	}
	return ""
}

func defaultVadPath() string {
	for _, candidate := range []string{
		filepath.Join("models", "silero_vad.onnx"),
		filepath.Join(defaultModelBaseDir(), "silero_vad.onnx"),
	} {
		if _, err := os.Stat(candidate); err == nil {
			return candidate
		}
	}
	return ""
}

func buildVAD(vadPath string) *sherpa.VoiceActivityDetector {
	if strings.TrimSpace(vadPath) == "" {
		return nil
	}
	if _, err := os.Stat(vadPath); err != nil {
		return nil
	}
	cfg := sherpa.VadModelConfig{
		SileroVad: sherpa.SileroVadModelConfig{
			Model:              vadPath,
			Threshold:          0.35,
			MinSilenceDuration: 0.3,
			MinSpeechDuration:  0.1,
			WindowSize:         512,
			MaxSpeechDuration:  30,
		},
		SampleRate: sampleRate,
		NumThreads: 1,
		Provider:   "cpu",
	}
	vad := sherpa.NewVoiceActivityDetector(&cfg, 10)
	if vad == nil {
		logMsg("warning: failed to initialize Silero VAD at %s", vadPath)
	}
	return vad
}

type vadGate struct {
	vad          *sherpa.VoiceActivityDetector
	preRoll      []float32
	silentChunks int
}

func newVadGate(vad *sherpa.VoiceActivityDetector) *vadGate {
	if vad != nil {
		vad.Reset()
	}
	return &vadGate{vad: vad}
}

func (g *vadGate) feed(samples []float32, accept func([]float32)) bool {
	if g.vad == nil {
		accept(samples)
		return true
	}
	g.vad.AcceptWaveform(samples)
	for !g.vad.IsEmpty() {
		g.vad.Pop()
	}
	if g.vad.IsSpeech() {
		if g.silentChunks >= 2 && len(g.preRoll) > 0 {
			accept(g.preRoll)
		}
		g.silentChunks = 0
		g.preRoll = g.preRoll[:0]
		accept(samples)
		return true
	}
	g.silentChunks++
	if g.silentChunks == 1 {
		// 560ms hangover so trailing consonants finish cleanly.
		accept(samples)
		return true
	}
	const maxPreRoll = sampleRate * 160 / 1000
	if len(samples) >= maxPreRoll {
		g.preRoll = append(g.preRoll[:0], samples[len(samples)-maxPreRoll:]...)
	} else {
		g.preRoll = append(g.preRoll[:0], samples...)
	}
	return false
}

func defaultGlossaryPath() string {
	if _, err := os.Stat("glossary.json"); err == nil {
		return "glossary.json"
	}
	return filepath.Join(defaultGlossaryDir(), "glossary.json")
}

func defaultDatasetDir() string {
	home, err := os.UserHomeDir()
	if err != nil {
		return ""
	}
	return filepath.Join(home, "voice-dataset")
}

func buildRecognizer(modelDir string, threads int, blankPenalty float32) *sherpa.OnlineRecognizer {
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
		BlankPenalty:   blankPenalty,
	}
	rec := sherpa.NewOnlineRecognizer(&cfg)
	if rec == nil {
		fmt.Fprintln(os.Stderr, "[ape-ptt] failed to initialize OnlineRecognizer")
		os.Exit(1)
	}
	return rec
}

func buildPunctuator(punctDir string) *sherpa.OnlinePunctuation {
	if strings.TrimSpace(punctDir) == "" {
		return nil
	}
	modelPath := filepath.Join(punctDir, "model.int8.onnx")
	vocabPath := filepath.Join(punctDir, "bpe.vocab")
	if _, err := os.Stat(modelPath); err != nil {
		return nil
	}
	cfg := sherpa.OnlinePunctuationConfig{
		Model: sherpa.OnlinePunctuationModelConfig{
			CnnBilstm:  modelPath,
			BpeVocab:   vocabPath,
			NumThreads: 2,
			Provider:   "cpu",
		},
	}
	punc := sherpa.NewOnlinePunctuation(&cfg)
	if punc == nil {
		logMsg("warning: failed to initialize OnlinePunctuation at %s", punctDir)
	}
	return punc
}

func extractTrailingPunct(original, punctuated string) string {
	orig := strings.TrimSpace(original)
	if orig == "" {
		return ""
	}
	switch orig[len(orig)-1] {
	case '.', '?', '!', ':', ';', ',':
		return ""
	}
	p := strings.TrimSpace(punctuated)
	if p == "" {
		return ""
	}
	switch p[len(p)-1] {
	case '.', '?', '!':
		return string(p[len(p)-1])
	default:
		return ""
	}
}

func trailingPunct(raw string, punc *sherpa.OnlinePunctuation) string {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return ""
	}
	switch trimmed[len(trimmed)-1] {
	case '.', '?', '!', ':', ';', ',':
		return ""
	}
	if punc != nil {
		// OnlinePunctuation withholds punctuation on the final token until a next word arrives.
		out := strings.TrimSpace(punc.AddPunct(trimmed + " Okay"))
		if idx := strings.LastIndex(strings.ToLower(out), " okay"); idx > 0 {
			before := strings.TrimSpace(out[:idx])
			if ep := extractTrailingPunct(trimmed, before); ep != "" {
				return ep
			}
		}
		if ep := extractTrailingPunct(trimmed, punc.AddPunct(trimmed)); ep != "" {
			return ep
		}
	}
	// Deterministic fallback for statements vs questions when punctuator is absent or undecided.
	lastSent := trimmed
	if idx := strings.LastIndexAny(trimmed, ".?!"); idx >= 0 && idx+1 < len(trimmed) {
		lastSent = strings.TrimSpace(trimmed[idx+1:])
	}
	fields := strings.Fields(strings.ToLower(lastSent))
	if len(fields) > 0 {
		switch fields[0] {
		case "who", "what", "when", "where", "why", "how", "is", "are", "was", "were", "do", "does", "did", "can", "could", "would", "should", "will":
			return "?"
		}
	}
	return "."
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
	keys := make([]string, 0, len(raw))
	for k := range raw {
		if strings.TrimSpace(k) != "" {
			keys = append(keys, k)
		}
	}
	sort.Slice(keys, func(i, j int) bool {
		li, lj := len(strings.TrimSpace(keys[i])), len(strings.TrimSpace(keys[j]))
		if li != lj {
			return li > lj
		}
		return keys[i] < keys[j]
	})
	rules := make([]glossaryRule, 0, len(keys))
	for _, k := range keys {
		rules = append(rules, compileGlossaryRule(k, raw[k]))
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

func pcmToFloat32Into(pcm []byte, dst []float32) []float32 {
	n := len(pcm) / 2
	if cap(dst) < n {
		dst = make([]float32, n)
	} else {
		dst = dst[:n]
	}
	for i := 0; i < n; i++ {
		s := int16(binary.LittleEndian.Uint16(pcm[i*2 : i*2+2]))
		dst[i] = float32(s) / 32768.0
	}
	return dst
}

func pcmToFloat32(pcm []byte) []float32 {
	return pcmToFloat32Into(pcm, nil)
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
	rec        *sherpa.OnlineRecognizer
	punc       *sherpa.OnlinePunctuation
	vad        *vadGate
	stream     *sherpa.OnlineStream
	rules      []glossaryRule
	proc       PostProcessor
	datasetDir string
	chunkBytes int
	audioPipe  io.ReadCloser
	stopAudio  func()
	stopCh     chan struct{}
	doneCh     chan struct{}
	pcmBuf     bytes.Buffer
	latestText string
	typedText  string
	typeCh     chan string
	typeDone   chan struct{}
}

func startUtterance(
	rec *sherpa.OnlineRecognizer,
	punc *sherpa.OnlinePunctuation,
	vad *sherpa.VoiceActivityDetector,
	rules []glossaryRule,
	proc PostProcessor,
	audioSource string,
	datasetDir string,
	chunkBytes int,
) (*utteranceSession, error) {
	audioPipe, stopAudio, err := startAudioCapture(audioSource)
	if err != nil {
		return nil, err
	}
	s := &utteranceSession{
		rec:        rec,
		punc:       punc,
		vad:        newVadGate(vad),
		stream:     sherpa.NewOnlineStream(rec),
		rules:      rules,
		proc:       proc,
		datasetDir: datasetDir,
		chunkBytes: chunkBytes,
		audioPipe:  audioPipe,
		stopAudio:  stopAudio,
		stopCh:     make(chan struct{}),
		doneCh:     make(chan struct{}),
	}
	if !proc.Enabled() {
		s.typeCh = make(chan string, 1)
		s.typeDone = make(chan struct{})
		go s.typeLoop()
	}
	go s.run()
	return s, nil
}

func (s *utteranceSession) typeLoop() {
	defer close(s.typeDone)
	for curr := range s.typeCh {
		s.typedText = typeDiff(s.typedText, curr)
	}
}

func (s *utteranceSession) enqueueLiveType(curr string) {
	if s.typeCh == nil {
		return
	}
	// Coalesce pending snapshot so audio capture/ASR never stalls on typing.
	for {
		select {
		case s.typeCh <- curr:
			return
		default:
			select {
			case <-s.typeCh:
			default:
			}
		}
	}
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
		s.enqueueLiveType(curr)
	}
}

func (s *utteranceSession) run() {
	defer close(s.doneCh)
	liveType := !s.proc.Enabled()
	buf := make([]byte, s.chunkBytes)
	samples := make([]float32, s.chunkBytes/2)
	for {
		select {
		case <-s.stopCh:
			return
		default:
		}
		n, err := io.ReadFull(s.audioPipe, buf)
		if n > 0 {
			usable := n - (n % 2)
			if usable > 0 {
				if s.pcmBuf.Len() < maxDatasetBytes {
					rem := maxDatasetBytes - s.pcmBuf.Len()
					if usable <= rem {
						s.pcmBuf.Write(buf[:usable])
					} else {
						s.pcmBuf.Write(buf[:rem])
					}
				}
				samples = pcmToFloat32Into(buf[:usable], samples)
				if s.vad.feed(samples, func(chunk []float32) {
					s.stream.AcceptWaveform(sampleRate, chunk)
				}) {
					s.decode(liveType)
				}
			}
		}
		if err != nil {
			return
		}
	}
}

func (s *utteranceSession) finish() {
	close(s.stopCh)
	// Close audioPipe before stopAudio so any blocked pipe writer unblocks immediately.
	if s.audioPipe != nil {
		_ = s.audioPipe.Close()
	}
	if s.stopAudio != nil {
		s.stopAudio()
	}
	<-s.doneCh

	s.stream.AcceptWaveform(sampleRate, make([]float32, sampleRate*6/5))
	s.stream.InputFinished()
	s.decode(!s.proc.Enabled())
	sherpa.DeleteOnlineStream(s.stream)

	if s.typeCh != nil {
		close(s.typeCh)
		<-s.typeDone
	}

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
		endP := trailingPunct(s.typedText, s.punc)
		if endP != "" {
			finalText = strings.TrimRight(finalText, " ") + endP
		}
		typeText(endP + " ")
	}

	pcmCopy := append([]byte(nil), s.pcmBuf.Bytes()...)
	writeWavAndManifestAsync(s.datasetDir, pcmCopy, finalText)
}

func runTestWav(rec *sherpa.OnlineRecognizer, punc *sherpa.OnlinePunctuation, vad *sherpa.VoiceActivityDetector, rules []glossaryRule, proc PostProcessor, wavPath string) int {
	text, dur, elapsed, err := transcribeWav(rec, punc, vad, rules, proc, wavPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "failed to transcribe wav %s: %v\n", wavPath, err)
		return 1
	}
	fmt.Printf("text: %s\naudio=%.2fs elapsed=%.3fs rtf=%.3f\n", text, dur, elapsed, elapsed/dur)
	return 0
}

func rulesOrRefresh(g *glossaryCache) []glossaryRule {
	if g == nil {
		return nil
	}
	return g.get()
}

func main() {
	testWav := flag.String("test", "", "Transcribe a WAV file and exit")
	benchManifest := flag.String("bench", "", "Run WER/CER/RTF benchmark over a NeMo manifest.jsonl and exit")
	testLLM := flag.String("test-llm", "", "Send text to the configured LLM endpoint and exit")
	modelDirFlag := flag.String("model-dir", defaultModelDir(), "Path to sherpa-onnx model directory")
	punctDirFlag := flag.String("punct-dir", envOr("APE_PTT_PUNCT_DIR", defaultPunctDir()), "Path to sherpa-onnx online punctuation directory for end-of-utterance punctuation (empty to disable)")
	vadFlag := flag.String("vad-model", envOr("APE_PTT_VAD_MODEL", defaultVadPath()), "Path to silero_vad.onnx for silence gating (empty to disable)")
	audioSourceFlag := flag.String("audio-source", envOr("APE_PTT_AUDIO_SOURCE", "default"), "Audio input source name (Linux PipeWire/PulseAudio; 'default' on Windows)")
	glossaryFlag := flag.String("glossary", envOr("APE_PTT_GLOSSARY", defaultGlossaryPath()), "Path to glossary JSON (empty to disable)")
	datasetFlag := flag.String("dataset-dir", envOr("APE_PTT_DATASET_DIR", defaultDatasetDir()), "Directory for WAV + manifest.jsonl capture (empty to disable)")
	keyCodeFlag := flag.Int("key-code", defaultPTTKeyCode(), "Push-to-talk key code (183 = Linux KEY_F13, 124 = Windows VK_F13)")
	threadsFlag := flag.Int("threads", 4, "ONNX Runtime CPU threads")
	chunkMs := flag.Int("chunk-ms", defaultChunkMs, "Audio read chunk size in ms")
	blankPenalty := flag.Float64("blank-penalty", 0.0, "Transducer blank token penalty (positive reduces dropped words on fast speech)")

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

	rec := buildRecognizer(*modelDirFlag, *threadsFlag, float32(*blankPenalty))
	defer sherpa.DeleteOnlineRecognizer(rec)
	punctDir := *punctDirFlag
	if punctDir == "" {
		sibling := filepath.Join(filepath.Dir(*modelDirFlag), defaultPunctName)
		if _, err := os.Stat(filepath.Join(sibling, "model.int8.onnx")); err == nil {
			punctDir = sibling
		}
	}
	punc := buildPunctuator(punctDir)
	if punc != nil {
		defer sherpa.DeleteOnlinePunctuation(punc)
	}
	vadSet := false
	flag.Visit(func(f *flag.Flag) {
		if f.Name == "vad-model" {
			vadSet = true
		}
	})
	vadPath := *vadFlag
	if !vadSet && vadPath == "" {
		sibling := filepath.Join(filepath.Dir(*modelDirFlag), "silero_vad.onnx")
		if _, err := os.Stat(sibling); err == nil {
			vadPath = sibling
		}
	}
	vad := buildVAD(vadPath)
	if vad != nil {
		defer sherpa.DeleteVoiceActivityDetector(vad)
	}
	logMsg(
		"Model loaded in %.2fs (model=%s, chunk=%dms, glossary=%d, punct=%v, vad=%v, llm=%v).",
		time.Since(t0).Seconds(),
		filepath.Base(*modelDirFlag),
		*chunkMs,
		len(rules),
		punc != nil,
		vad != nil,
		proc.Enabled(),
	)

	if *testWav != "" {
		os.Exit(runTestWav(rec, punc, vad, rules, proc, *testWav))
	}
	if *benchManifest != "" {
		os.Exit(runBench(rec, punc, vad, rules, proc, *benchManifest))
	}

	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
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
				sess, err := startUtterance(rec, punc, vad, rulesOrRefresh(glossary), proc, *audioSourceFlag, *datasetFlag, chunkBytes)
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
