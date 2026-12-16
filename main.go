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
	"sync/atomic"
	"syscall"
	"time"
	"unicode"
	"unicode/utf8"

	sherpa "github.com/k2-fsa/sherpa-onnx-go/sherpa_onnx"
)

const (
	sampleRate       = 16000
	defaultChunkMs   = 560
	maxDatasetBytes  = sampleRate * 2 * 300 // 5 minutes max per clip (9.6 MB)
	defaultModelName = "sherpa-onnx-nemotron-speech-streaming-en-0.6b-560ms-int8-2026-04-25"
	defaultPunctName = "sherpa-onnx-online-punct-en-2024-08-06"

	defaultPrerollMs     = 250
	audioFrameMs         = 20
	mutedHoldThreshold   = 1500 * time.Millisecond
	mutedPeakThreshold   = 50
	smartSpacingWindow   = 30 * time.Second
	scratchPrevWindow    = 5 * time.Second
	tapToggleThreshold   = 280 * time.Millisecond
	captureIdleTimeout   = 3 * time.Second
	audioSubBufferFrames = 1024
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

type glossaryProfile struct {
	Match       string            `json:"match"`
	NewlineMode string            `json:"newline_mode"`
	Rules       map[string]string `json:"rules"`
	re          *regexp.Regexp
}

type glossarySet struct {
	global   map[string]string
	profiles []glossaryProfile
}

func trimRuleMap(raw map[string]string) map[string]string {
	out := make(map[string]string, len(raw))
	for k, v := range raw {
		if key := strings.TrimSpace(k); key != "" {
			out[key] = v
		}
	}
	return out
}

func compileGlossaryRule(pattern, replacement string) glossaryRule {
	re := regexp.MustCompile(`(?i)\b` + regexp.QuoteMeta(strings.TrimSpace(pattern)) + `\b`)
	return glossaryRule{re: re, repl: replacement}
}

func parseGlossaryBytes(data []byte, path string) *glossarySet {
	var raw map[string]json.RawMessage
	if err := json.Unmarshal(data, &raw); err != nil {
		logMsg("warning: failed to parse %s: %v", path, err)
		return nil
	}
	flat := true
	for _, v := range raw {
		var s string
		if err := json.Unmarshal(v, &s); err != nil {
			flat = false
			break
		}
	}
	if flat {
		global := make(map[string]string, len(raw))
		for k, v := range raw {
			var s string
			if err := json.Unmarshal(v, &s); err == nil {
				if key := strings.TrimSpace(k); key != "" {
					global[key] = s
				}
			}
		}
		return &glossarySet{global: global}
	}

	var structured struct {
		Global   map[string]string `json:"global"`
		Profiles []glossaryProfile `json:"profiles"`
	}
	if err := json.Unmarshal(data, &structured); err != nil {
		logMsg("warning: failed to parse %s: %v", path, err)
		return nil
	}
	set := &glossarySet{global: trimRuleMap(structured.Global)}
	for _, p := range structured.Profiles {
		p.Match = strings.TrimSpace(p.Match)
		if p.Match == "" {
			continue
		}
		re, err := regexp.Compile("(?i)" + p.Match)
		if err != nil {
			logMsg("warning: invalid glossary profile match %q in %s: %v", p.Match, path, err)
			continue
		}
		p.re = re
		p.NewlineMode = strings.ToLower(strings.TrimSpace(p.NewlineMode))
		if p.NewlineMode == "" {
			p.NewlineMode = "enter"
		}
		if p.NewlineMode != "enter" && p.NewlineMode != "shift_enter" {
			logMsg("warning: invalid newline_mode %q in profile %q (using enter)", p.NewlineMode, p.Match)
			p.NewlineMode = "enter"
		}
		p.Rules = trimRuleMap(p.Rules)
		set.profiles = append(set.profiles, p)
	}
	return set
}

func loadGlossarySet(path string) *glossarySet {
	if path == "" {
		return nil
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return nil
	}
	return parseGlossaryBytes(data, path)
}

func compileGlossaryRules(raw map[string]string) []glossaryRule {
	keys := make([]string, 0, len(raw))
	for k := range raw {
		if key := strings.TrimSpace(k); key != "" {
			keys = append(keys, key)
		}
	}
	sort.Slice(keys, func(i, j int) bool {
		if len(keys[i]) != len(keys[j]) {
			return len(keys[i]) > len(keys[j])
		}
		return keys[i] < keys[j]
	})
	rules := make([]glossaryRule, 0, len(keys))
	for _, k := range keys {
		rules = append(rules, compileGlossaryRule(k, raw[k]))
	}
	return rules
}

func (g *glossarySet) globalRules() []glossaryRule {
	if g == nil {
		return nil
	}
	return compileGlossaryRules(g.global)
}

func (g *glossarySet) matchWindow(app, title string) (map[string]string, string) {
	merged := make(map[string]string)
	mode := "enter"
	if g == nil {
		return merged, mode
	}
	for k, v := range g.global {
		merged[k] = v
	}
	target := strings.TrimSpace(app + " " + title)
	for _, p := range g.profiles {
		if p.re == nil || !p.re.MatchString(target) {
			continue
		}
		for k, v := range p.Rules {
			merged[k] = v
		}
		if p.NewlineMode == "enter" || p.NewlineMode == "shift_enter" {
			mode = p.NewlineMode
		}
	}
	return merged, mode
}

func (g *glossarySet) rulesFor(app, title string) []glossaryRule {
	merged, _ := g.matchWindow(app, title)
	return compileGlossaryRules(merged)
}

func (g *glossarySet) newlineModeFor(app, title string) string {
	_, mode := g.matchWindow(app, title)
	return mode
}

func loadGlossary(path string) []glossaryRule {
	set := loadGlossarySet(path)
	if set == nil {
		return nil
	}
	return set.globalRules()
}

func applyGlossary(text string, rules []glossaryRule) string {
	out := text
	for _, r := range rules {
		out = r.re.ReplaceAllString(out, r.repl)
	}
	return out
}

func prerollBufferBytes(ms int) int {
	if ms <= 0 {
		return 0
	}
	n := sampleRate * 2 * ms / 1000
	return n &^ 1
}

type pcmRingBuffer struct {
	buf    []byte
	write  int
	filled int
}

func newPCMRingBuffer(maxBytes int) *pcmRingBuffer {
	if maxBytes < 0 {
		maxBytes = 0
	}
	return &pcmRingBuffer{buf: make([]byte, maxBytes)}
}

func (r *pcmRingBuffer) Reset() {
	if r == nil {
		return
	}
	r.write = 0
	r.filled = 0
}

func (r *pcmRingBuffer) Write(p []byte) {
	if r == nil || len(r.buf) == 0 || len(p) == 0 {
		return
	}
	if len(p) >= len(r.buf) {
		copy(r.buf, p[len(p)-len(r.buf):])
		r.write = 0
		r.filled = len(r.buf)
		return
	}
	n := copy(r.buf[r.write:], p)
	if n < len(p) {
		copy(r.buf, p[n:])
	}
	r.write = (r.write + len(p)) % len(r.buf)
	r.filled += len(p)
	if r.filled > len(r.buf) {
		r.filled = len(r.buf)
	}
}

func (r *pcmRingBuffer) Snapshot() []byte {
	if r == nil || r.filled == 0 {
		return nil
	}
	out := make([]byte, r.filled)
	if r.filled < len(r.buf) {
		copy(out, r.buf[:r.filled])
		return out
	}
	n := copy(out, r.buf[r.write:])
	copy(out[n:], r.buf[:r.write])
	return out
}

var (
	scratchThatTrailingRe = regexp.MustCompile(`(?i)\bscratch\s+that\b[[:space:][:punct:]]*$`)
	scratchThatCommandRe  = regexp.MustCompile(`(?i)\bscratch\s+that\b[[:space:][:punct:]]*`)
	newParagraphRe        = regexp.MustCompile(`(?i)\s*\bnew\s+paragraph\b\s*`)
	newLineRe             = regexp.MustCompile(`(?i)\s*\bnew\s+line\b\s*`)
	wordSpanRe            = regexp.MustCompile(`[\p{L}\p{N}']+`)
)

func hasTrailingScratchThat(text string) bool {
	return scratchThatTrailingRe.MatchString(text)
}

func stripTrailingScratchThat(text string) string {
	return strings.TrimSpace(scratchThatTrailingRe.ReplaceAllString(text, ""))
}

// analyzeLiveScratch splits a cumulative streaming hypothesis at the last
// spoken "scratch that" command. Everything through that command is discarded,
// and the returned segment is the remaining live text after it.
func analyzeLiveScratch(raw string) (segment string, events int, firstStandalone bool) {
	matches := scratchThatCommandRe.FindAllStringIndex(raw, -1)
	if len(matches) == 0 {
		return raw, 0, false
	}
	firstStandalone = strings.TrimSpace(raw[:matches[0][0]]) == ""
	last := matches[len(matches)-1]
	segment = strings.TrimSpace(raw[last[1]:])
	return segment, len(matches), firstStandalone
}

func expandSpokenMacros(text string) string {
	out := newParagraphRe.ReplaceAllString(text, "\n\n")
	out = newLineRe.ReplaceAllString(out, "\n")
	return out
}

type wordSpan struct {
	start int
	end   int
	norm  string
}

func tokenizeWords(s string) []wordSpan {
	idxs := wordSpanRe.FindAllStringIndex(s, -1)
	words := make([]wordSpan, 0, len(idxs))
	for _, idx := range idxs {
		norm := strings.ToLower(s[idx[0]:idx[1]])
		if norm == "" {
			continue
		}
		words = append(words, wordSpan{start: idx[0], end: idx[1], norm: norm})
	}
	return words
}

func onlyWhitespace(s string) bool {
	for _, r := range s {
		if !unicode.IsSpace(r) {
			return false
		}
	}
	return true
}

// dedupStutter deterministically collapses repeated consecutive words and
// repeated 2-3 word stutters while preserving the first occurrence and trailing punctuation.
func dedupStutter(text string) string {
	for {
		changed := false
		words := tokenizeWords(text)
		for n := 3; n >= 1 && !changed; n-- {
			for i := 0; i+2*n <= len(words); i++ {
				contiguous := true
				for k := i; k < i+2*n-1; k++ {
					if !onlyWhitespace(text[words[k].end:words[k+1].start]) {
						contiguous = false
						break
					}
				}
				if !contiguous {
					continue
				}
				match := true
				for k := 0; k < n; k++ {
					if words[i+k].norm != words[i+n+k].norm {
						match = false
						break
					}
				}
				if !match {
					continue
				}
				start := words[i+n-1].end
				end := words[i+2*n-1].end
				text = text[:start] + text[end:]
				changed = true
				break
			}
		}
		if !changed {
			return text
		}
	}
}

func windowKey(app, title string) string {
	return strings.ToLower(strings.TrimSpace(app)) + "|" + strings.ToLower(strings.TrimSpace(title))
}

func textNeedsLeadingSpace(text string) bool {
	if text == "" {
		return false
	}
	r, _ := utf8.DecodeRuneInString(text)
	return !unicode.IsSpace(r) && !unicode.IsPunct(r)
}

func withinSpacingWindow(now, lastEnd time.Time, lastWindow, currentWindow string, lastEndedWithWhitespace bool) bool {
	if lastEnd.IsZero() || lastEndedWithWhitespace {
		return false
	}
	if lastWindow != currentWindow {
		return false
	}
	if now.Before(lastEnd) {
		return false
	}
	return now.Sub(lastEnd) <= smartSpacingWindow
}

func shouldPrependSpace(now, lastEnd time.Time, lastWindow, currentWindow string, lastEndedWithWhitespace bool, nextText string) bool {
	return withinSpacingWindow(now, lastEnd, lastWindow, currentWindow, lastEndedWithWhitespace) && textNeedsLeadingSpace(nextText)
}

func shouldScratchPrevious(now, lastEnd time.Time, lastWindow, currentWindow string) bool {
	if lastEnd.IsZero() || lastWindow != currentWindow {
		return false
	}
	if now.Before(lastEnd) {
		return false
	}
	return now.Sub(lastEnd) <= scratchPrevWindow
}

func endsWithWhitespace(text string) bool {
	if text == "" {
		return false
	}
	r, _ := utf8.DecodeLastRuneInString(text)
	return unicode.IsSpace(r)
}

func pcmPeakAbs(pcm []byte) int {
	peak := 0
	usable := len(pcm) - len(pcm)%2
	for i := 0; i < usable; i += 2 {
		v := int(int16(binary.LittleEndian.Uint16(pcm[i : i+2])))
		if v < 0 {
			v = -v
		}
		if v > peak {
			peak = v
		}
	}
	return peak
}

func updatePeakAbs(current int, pcm []byte) int {
	if p := pcmPeakAbs(pcm); p > current {
		return p
	}
	return current
}

func isMutedMic(peak int, held time.Duration) bool {
	return held > mutedHoldThreshold && peak < mutedPeakThreshold
}

func isShortTap(held time.Duration) bool {
	return held >= 0 && held < tapToggleThreshold
}

type audioRead struct {
	data []byte
	err  error
}

func sleepContext(ctx context.Context, d time.Duration) bool {
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return false
	case <-t.C:
		return true
	}
}

type audioSubscription struct {
	ch chan []byte
}

type audioHub struct {
	mu         sync.Mutex
	ring       *pcmRingBuffer
	active     *audioSubscription
	source     string
	frameBytes int
	prerollMs  int
	stopOnce   sync.Once
	cancel     context.CancelFunc
	doneCh     chan struct{}
	lastFrame  atomic.Int64
}

func startAudioHub(parent context.Context, source string, prerollMs, frameBytes int) *audioHub {
	ctx, cancel := context.WithCancel(parent)
	h := &audioHub{
		ring:       newPCMRingBuffer(prerollBufferBytes(prerollMs)),
		source:     source,
		frameBytes: frameBytes,
		prerollMs:  prerollMs,
		cancel:     cancel,
		doneCh:     make(chan struct{}),
	}
	go h.run(ctx)
	return h
}

func (h *audioHub) stop() {
	if h == nil {
		return
	}
	h.stopOnce.Do(func() {
		h.cancel()
		<-h.doneCh
	})
}

func (h *audioHub) publish(frame []byte) {
	h.mu.Lock()
	defer h.mu.Unlock()
	if h.ring != nil {
		h.ring.Write(frame)
	}
	if h.active == nil {
		return
	}
	owned := make([]byte, len(frame))
	copy(owned, frame)
	select {
	case h.active.ch <- owned:
	default:
		select {
		case <-h.active.ch:
		default:
		}
		select {
		case h.active.ch <- owned:
		default:
		}
	}
}

func (h *audioHub) begin() ([]byte, <-chan []byte, func()) {
	h.mu.Lock()
	defer h.mu.Unlock()
	var preroll []byte
	if h.ring != nil {
		preroll = h.ring.Snapshot()
	}
	sub := &audioSubscription{ch: make(chan []byte, audioSubBufferFrames)}
	h.active = sub
	var once sync.Once
	detach := func() {
		once.Do(func() {
			h.mu.Lock()
			if h.active == sub {
				h.active = nil
				close(sub.ch)
			}
			h.mu.Unlock()
		})
	}
	return preroll, sub.ch, detach
}

func (h *audioHub) run(ctx context.Context) {
	defer close(h.doneCh)
	retry := 500 * time.Millisecond
	started := false
	for {
		if ctx.Err() != nil {
			return
		}
		pipe, stop, err := startAudioCapture(h.source)
		if err != nil {
			logMsg("warning: audio capture failed: %v (retrying)", err)
			if !sleepContext(ctx, retry) {
				return
			}
			if retry < 5*time.Second {
				retry *= 2
				if retry > 5*time.Second {
					retry = 5 * time.Second
				}
			}
			continue
		}
		h.mu.Lock()
		if h.ring != nil {
			h.ring.Reset()
		}
		h.mu.Unlock()
		h.lastFrame.Store(time.Now().UnixNano())
		if !started {
			logMsg("Audio capture started (source=%s, preroll=%dms).", h.source, h.prerollMs)
			started = true
		} else {
			logMsg("Audio capture restarted (source=%s).", h.source)
		}
		retry = 500 * time.Millisecond

		capCtx, capCancel := context.WithCancel(ctx)
		var stopOnce sync.Once
		doStop := func() { stopOnce.Do(stop) }
		readerDone := make(chan struct{})
		readCh := make(chan audioRead, 8)
		go func() {
			defer close(readerDone)
			buf := make([]byte, h.frameBytes)
			for {
				n, rerr := io.ReadFull(pipe, buf)
				if n > 0 {
					usable := n - n%2
					if usable > 0 {
						h.publish(buf[:usable])
						h.lastFrame.Store(time.Now().UnixNano())
						select {
						case readCh <- audioRead{}:
						default:
						}
					}
				}
				if rerr != nil {
					select {
					case readCh <- audioRead{err: rerr}:
					case <-capCtx.Done():
					}
					return
				}
			}
		}()
		cleanup := func() {
			capCancel()
			_ = pipe.Close()
			doStop()
			<-readerDone
		}
		idle := time.NewTimer(captureIdleTimeout)
		restart := false
		for !restart {
			select {
			case <-ctx.Done():
				idle.Stop()
				cleanup()
				return
			case <-idle.C:
				last := time.Unix(0, h.lastFrame.Load())
				if remaining := captureIdleTimeout - time.Since(last); remaining > 0 {
					idle.Reset(remaining)
					continue
				}
				logMsg("warning: audio capture stalled; restarting")
				cleanup()
				restart = true
			case rr := <-readCh:
				if rr.err != nil {
					idle.Stop()
					cleanup()
					if ctx.Err() != nil {
						return
					}
					logMsg("warning: audio capture ended: %v (retrying)", rr.err)
					restart = true
				} else {
					if !idle.Stop() {
						select {
						case <-idle.C:
						default:
						}
					}
					idle.Reset(captureIdleTimeout)
				}
			}
		}
		h.mu.Lock()
		if h.ring != nil {
			h.ring.Reset()
		}
		h.mu.Unlock()
		if ctx.Err() != nil {
			return
		}
		if !sleepContext(ctx, retry) {
			return
		}
	}
}

type glossaryCache struct {
	path    string
	modTime time.Time
	set     *glossarySet
}

func (g *glossaryCache) refresh() *glossarySet {
	if g.path == "" {
		return nil
	}
	info, err := os.Stat(g.path)
	if err != nil {
		return g.set
	}
	if g.set == nil || !info.ModTime().Equal(g.modTime) {
		g.set = loadGlossarySet(g.path)
		g.modTime = info.ModTime()
		count := 0
		if g.set != nil {
			count = len(g.set.global)
			for _, p := range g.set.profiles {
				count += len(p.Rules)
			}
		}
		logMsg("Glossary reloaded (%d rules).", count)
	}
	return g.set
}

func (g *glossaryCache) get() []glossaryRule {
	set := g.refresh()
	if set == nil {
		return nil
	}
	return set.globalRules()
}

func (g *glossaryCache) getSet() *glossarySet {
	return g.refresh()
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

func typeFormattedText(text string, shiftEnter bool) {
	if text == "" {
		return
	}
	parts := strings.Split(text, "\n")
	for i, part := range parts {
		if i > 0 {
			sendNewline(shiftEnter)
		}
		if part != "" {
			typeText(part)
		}
	}
}

func typeDiffWithNewlines(prev, curr string, shiftEnter bool) string {
	backspaces, delta := computeDiff(prev, curr)
	if backspaces > 0 {
		sendBackspaces(backspaces)
	}
	if delta != "" {
		typeFormattedText(delta, shiftEnter)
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

type dictationState struct {
	lastEndTime             time.Time
	lastWindowKey           string
	lastEndedWithWhitespace bool
	lastInsertedRunes       int
}

type utteranceGate struct {
	mu   sync.Mutex
	cond *sync.Cond
	next uint64
	turn uint64
}

func newUtteranceGate() *utteranceGate {
	g := &utteranceGate{}
	g.cond = sync.NewCond(&g.mu)
	return g
}

func (g *utteranceGate) issue() uint64 {
	g.mu.Lock()
	id := g.next
	g.next++
	g.mu.Unlock()
	return id
}

func (g *utteranceGate) wait(id uint64) {
	g.mu.Lock()
	for g.turn != id {
		g.cond.Wait()
	}
	g.mu.Unlock()
}

func (g *utteranceGate) advance(id uint64) {
	g.mu.Lock()
	if g.turn == id {
		g.turn++
		g.cond.Broadcast()
	}
	g.mu.Unlock()
}

type audioCaptureHandle struct {
	preroll []byte
	audioCh <-chan []byte
	detach  func()
}

func beginAudioCapture(hub *audioHub) *audioCaptureHandle {
	if hub != nil {
		preroll, audioCh, detach := hub.begin()
		return &audioCaptureHandle{preroll: preroll, audioCh: audioCh, detach: detach}
	}
	ch := make(chan []byte)
	close(ch)
	return &audioCaptureHandle{audioCh: ch, detach: func() {}}
}

type utteranceOptions struct {
	shiftEnter   bool
	dedupStutter bool
	windowKey    string
	startTime    time.Time
	capture      *audioCaptureHandle
	gate         *utteranceGate
	state        *dictationState
	wg           *sync.WaitGroup
}

type utteranceResult struct {
	logicalText       string
	insertedText      string
	windowKey         string
	scratched         bool
	scratchedPrevious bool
	standaloneScratch bool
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
	preroll    []byte
	audioCh    <-chan []byte
	detach     func()
	pcmBuf     bytes.Buffer
	pending    []byte
	samples    []float32
	latestText string
	typedText  string
	typeCh     chan liveTypeUpdate
	typeDone   chan struct{}

	shiftEnter            bool
	dedup                 bool
	windowKey             string
	startTime             time.Time
	spacingEligible       bool
	prefixApplied         bool
	prevWindowKey         string
	prevEndTime           time.Time
	prevInsertedRunes     int
	peak                  int
	mutedAlerted          bool
	scratchAtEnd          bool
	scratchStandalone     bool
	scratchEventsSeen     int
	scratchedPreviousLive bool

	gate          *utteranceGate
	gateID        uint64
	state         *dictationState
	wg            *sync.WaitGroup
	releaseUnixNs atomic.Int64
}

func startUtterance(
	rec *sherpa.OnlineRecognizer,
	punc *sherpa.OnlinePunctuation,
	vad *sherpa.VoiceActivityDetector,
	rules []glossaryRule,
	proc PostProcessor,
	datasetDir string,
	chunkBytes int,
	opts utteranceOptions,
) (*utteranceSession, error) {
	capture := opts.capture
	if capture == nil {
		capture = beginAudioCapture(nil)
	}
	if opts.startTime.IsZero() {
		opts.startTime = time.Now()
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
		preroll:    capture.preroll,
		audioCh:    capture.audioCh,
		detach:     capture.detach,
		shiftEnter: opts.shiftEnter,
		dedup:      opts.dedupStutter,
		windowKey:  opts.windowKey,
		startTime:  opts.startTime,
		gate:       opts.gate,
		state:      opts.state,
		wg:         opts.wg,
	}
	if !proc.Enabled() {
		s.typeCh = make(chan liveTypeUpdate, 1)
		s.typeDone = make(chan struct{})
		go s.typeLoop()
	}
	if opts.gate != nil {
		s.gateID = opts.gate.issue()
	}
	if opts.wg != nil {
		opts.wg.Add(1)
	}
	go s.runPipeline()
	return s, nil
}

func (s *utteranceSession) release() {
	if s == nil {
		return
	}
	s.releaseUnixNs.CompareAndSwap(0, time.Now().UnixNano())
	if s.detach != nil {
		s.detach()
	}
}

func (s *utteranceSession) releaseTime() time.Time {
	ns := s.releaseUnixNs.Load()
	if ns == 0 {
		return time.Now()
	}
	return time.Unix(0, ns)
}

func (s *utteranceSession) prepareState() {
	if s.state == nil {
		return
	}
	s.spacingEligible = withinSpacingWindow(s.startTime, s.state.lastEndTime, s.state.lastWindowKey, s.windowKey, s.state.lastEndedWithWhitespace)
	s.prevWindowKey = s.state.lastWindowKey
	s.prevEndTime = s.state.lastEndTime
	s.prevInsertedRunes = s.state.lastInsertedRunes
}

func (s *utteranceSession) applyState(res utteranceResult) {
	st := s.state
	if st == nil {
		return
	}
	now := s.releaseTime()
	switch {
	case res.insertedText != "":
		st.lastEndTime = now
		st.lastWindowKey = res.windowKey
		st.lastEndedWithWhitespace = endsWithWhitespace(res.insertedText)
		st.lastInsertedRunes = utf8.RuneCountInString(res.insertedText)
	case res.scratchedPrevious:
		*st = dictationState{
			lastEndTime:             now,
			lastWindowKey:           res.windowKey,
			lastEndedWithWhitespace: true,
		}
	case res.scratched:
		// Current utterance was removed; leave the previous spacing state intact.
	}
}

func (s *utteranceSession) runPipeline() {
	if s.wg != nil {
		defer s.wg.Done()
	}
	if s.gate != nil {
		s.gate.wait(s.gateID)
		defer s.gate.advance(s.gateID)
	}
	s.prepareState()
	s.run()
	res := s.finalize()
	s.applyState(res)
}

type liveTypeUpdate struct {
	text            string
	reset           bool
	extraBackspaces int
}

func mergeLiveUpdates(pending, next liveTypeUpdate) liveTypeUpdate {
	if pending.reset {
		next.reset = true
	}
	if pending.extraBackspaces > 0 {
		next.reset = true
		next.extraBackspaces += pending.extraBackspaces
	}
	return next
}

func (s *utteranceSession) typeLoop() {
	defer close(s.typeDone)
	for update := range s.typeCh {
		s.applyLiveUpdate(update)
	}
}

func (s *utteranceSession) applyLiveUpdate(update liveTypeUpdate) {
	if update.reset {
		n := utf8.RuneCountInString(s.typedText)
		if total := n + update.extraBackspaces; total > 0 {
			sendBackspaces(total)
		}
		s.typedText = ""
		if update.text != "" {
			typeFormattedText(update.text, s.shiftEnter)
			s.typedText = update.text
		}
		return
	}
	if update.extraBackspaces > 0 {
		sendBackspaces(update.extraBackspaces)
	}
	s.typedText = typeDiffWithNewlines(s.typedText, update.text, s.shiftEnter)
}

func (s *utteranceSession) enqueueLiveType(update liveTypeUpdate) {
	if s.typeCh == nil {
		return
	}
	// Coalesce pending snapshot so audio capture/ASR never stalls on typing.
	for {
		select {
		case s.typeCh <- update:
			return
		default:
			select {
			case pending := <-s.typeCh:
				update = mergeLiveUpdates(pending, update)
			default:
			}
		}
	}
}

func (s *utteranceSession) cleanGlossary(raw string) string {
	t := applyGlossary(raw, s.rules)
	if s.dedup && t != "" {
		t = dedupStutter(t)
	}
	return t
}

func (s *utteranceSession) transformTranscript(raw string) (string, bool) {
	t := s.cleanGlossary(raw)
	scratch := hasTrailingScratchThat(t)
	if scratch {
		t = stripTrailingScratchThat(t)
	}
	return t, scratch
}

func (s *utteranceSession) handleLiveTranscript(raw string) {
	segmentRaw, events, firstStandalone := analyzeLiveScratch(raw)
	if events < s.scratchEventsSeen {
		// Streaming ASR revised away a command we already executed; keep the
		// discarded prefix discarded rather than resurrecting old text.
		return
	}
	reset := false
	extraBackspaces := 0
	if events > s.scratchEventsSeen {
		reset = true
		if s.scratchEventsSeen == 0 && firstStandalone && !s.scratchedPreviousLive {
			if shouldScratchPrevious(s.startTime, s.prevEndTime, s.prevWindowKey, s.windowKey) && s.prevInsertedRunes > 0 {
				extraBackspaces = s.prevInsertedRunes
				s.scratchedPreviousLive = true
				s.spacingEligible = false
				s.prefixApplied = false
			}
		}
		s.scratchEventsSeen = events
	}
	clean := s.cleanGlossary(segmentRaw)
	disp := expandSpokenMacros(clean)
	disp = s.applyPrefix(disp)
	s.latestText = disp
	s.enqueueLiveType(liveTypeUpdate{text: disp, reset: reset, extraBackspaces: extraBackspaces})
}

func (s *utteranceSession) applyPrefix(text string) string {
	if text == "" || !s.spacingEligible {
		return text
	}
	if s.prefixApplied {
		if r, _ := utf8.DecodeRuneInString(text); unicode.IsSpace(r) {
			return text
		}
		return " " + text
	}
	if !textNeedsLeadingSpace(text) {
		return text
	}
	s.prefixApplied = true
	return " " + text
}

func (s *utteranceSession) decode(liveType bool) {
	for s.rec.IsReady(s.stream) {
		s.rec.Decode(s.stream)
	}
	res := s.rec.GetResult(s.stream)
	raw := res.Text
	if !utf8.ValidString(raw) {
		return
	}
	if liveType {
		s.handleLiveTranscript(raw)
		return
	}
	clean, scratch := s.transformTranscript(raw)
	s.scratchAtEnd = scratch
	s.scratchStandalone = scratch && clean == ""
	s.latestText = clean
}

func (s *utteranceSession) maybeAlertMuted() {
	if s.mutedAlerted || !isMutedMic(s.peak, time.Since(s.startTime)) {
		return
	}
	s.mutedAlerted = true
	alertMutedMic()
}

func (s *utteranceSession) feedChunk(pcm []byte, liveType bool) {
	usable := len(pcm) - len(pcm)%2
	if usable <= 0 {
		return
	}
	s.samples = pcmToFloat32Into(pcm[:usable], s.samples)
	if s.vad.feed(s.samples, func(chunk []float32) {
		s.stream.AcceptWaveform(sampleRate, chunk)
	}) {
		s.decode(liveType)
	}
}

func (s *utteranceSession) ingestPCM(pcm []byte, liveType bool) {
	usable := len(pcm) - len(pcm)%2
	if usable <= 0 {
		return
	}
	pcm = pcm[:usable]
	if s.pcmBuf.Len() < maxDatasetBytes {
		rem := maxDatasetBytes - s.pcmBuf.Len()
		if usable <= rem {
			s.pcmBuf.Write(pcm)
		} else {
			s.pcmBuf.Write(pcm[:rem])
		}
	}
	s.peak = updatePeakAbs(s.peak, pcm)
	s.maybeAlertMuted()
	s.pending = append(s.pending, pcm...)
	for len(s.pending) >= s.chunkBytes {
		chunk := s.pending[:s.chunkBytes]
		s.feedChunk(chunk, liveType)
		copy(s.pending, s.pending[s.chunkBytes:])
		s.pending = s.pending[:len(s.pending)-s.chunkBytes]
	}
}

func (s *utteranceSession) run() {
	liveType := !s.proc.Enabled()
	if len(s.preroll) > 0 {
		s.ingestPCM(s.preroll, liveType)
		s.preroll = nil
	}
	for frame := range s.audioCh {
		s.ingestPCM(frame, liveType)
	}
	if len(s.pending) > 0 {
		usable := len(s.pending) - len(s.pending)%2
		if usable > 0 {
			s.feedChunk(s.pending[:usable], liveType)
		}
		s.pending = s.pending[:0]
	}
}

func (s *utteranceSession) finalize() utteranceResult {
	s.maybeAlertMuted()

	s.stream.AcceptWaveform(sampleRate, make([]float32, sampleRate*6/5))
	s.stream.InputFinished()
	s.decode(!s.proc.Enabled())
	sherpa.DeleteOnlineStream(s.stream)

	if s.typeCh != nil {
		close(s.typeCh)
		<-s.typeDone
	}

	res := utteranceResult{
		windowKey:         s.windowKey,
		standaloneScratch: s.scratchStandalone,
	}
	if s.proc.Enabled() {
		if s.scratchAtEnd {
			if n := utf8.RuneCountInString(s.typedText); n > 0 {
				sendBackspaces(n)
				s.typedText = ""
			}
			if s.scratchStandalone && shouldScratchPrevious(s.startTime, s.prevEndTime, s.prevWindowKey, s.windowKey) && s.prevInsertedRunes > 0 {
				sendBackspaces(s.prevInsertedRunes)
				res.scratchedPrevious = true
			}
			res.scratched = true
			return res
		}
		base := strings.TrimSpace(s.latestText)
		if base != "" {
			polished, err := s.proc.Process(context.Background(), base)
			if err != nil {
				logMsg("warning: llm post-process failed (using raw): %v", err)
			} else {
				base = polished
			}
		}
		text := expandSpokenMacros(base)
		text = s.applyPrefix(text)
		if text != "" {
			typeFormattedText(text, s.shiftEnter)
		}
		logicalText := text
		if s.prefixApplied && strings.HasPrefix(logicalText, " ") {
			logicalText = logicalText[1:]
		}
		res.logicalText = logicalText
		res.insertedText = text
	} else {
		display := s.latestText
		if strings.TrimSpace(s.typedText) != "" || strings.TrimSpace(display) != "" {
			if !endsWithWhitespace(display) {
				if endP := trailingPunct(s.typedText, s.punc); endP != "" {
					display = strings.TrimRight(display, " ") + endP
					typeText(endP)
				}
			}
		}
		logicalText := display
		if s.prefixApplied && strings.HasPrefix(logicalText, " ") {
			logicalText = logicalText[1:]
		}
		res.logicalText = logicalText
		res.insertedText = display
		res.scratched = s.scratchEventsSeen > 0
		res.scratchedPrevious = s.scratchedPreviousLive
	}
	if res.insertedText != "" {
		pcmCopy := append([]byte(nil), s.pcmBuf.Bytes()...)
		writeWavAndManifestAsync(s.datasetDir, pcmCopy, res.logicalText)
	}
	return res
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
	prerollMs := flag.Int("preroll-ms", defaultPrerollMs, "Pre-roll ring buffer in ms prepended on key press (0 disables)")
	dedupStutterFlag := flag.Bool("dedup-stutter", true, "Collapse consecutive repeated words and short stutters")
	tapToggleFlag := flag.Bool("tap-toggle", false, "Enable hybrid short-tap (<280ms) toggle vs hold push-to-talk")

	llmURL := flag.String("llm-url", envOr("APE_PTT_LLM_URL", ""), "OpenAI-compatible base or /chat/completions URL (empty = live typing)")
	llmModel := flag.String("llm-model", envOr("APE_PTT_LLM_MODEL", ""), "Model name for the LLM endpoint")
	llmPrompt := flag.String("llm-prompt", envOr("APE_PTT_LLM_PROMPT", defaultLLMPrompt), "System prompt for LLM post-processing")
	llmTimeout := flag.Duration("llm-timeout", 5*time.Second, "Timeout for LLM post-processing request")
	flag.Parse()

	if *chunkMs < 40 {
		*chunkMs = 40
	}
	if *prerollMs < 0 {
		*prerollMs = 0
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

	frameBytes := sampleRate * audioFrameMs / 1000 * 2
	hub := startAudioHub(ctx, *audioSourceFlag, *prerollMs, frameBytes)

	events := make(chan keyEvent, 16)
	cleanup := startInputWatcher(ctx, *keyCodeFlag, events)
	defer cleanup()

	var active *utteranceSession
	var state dictationState
	gate := newUtteranceGate()
	var utteranceWG sync.WaitGroup
	var pressedAt time.Time
	handsFree := false

	finishActive := func() {
		if active == nil {
			return
		}
		active.release()
		active = nil
		handsFree = false
	}

	startActive := func(pressTime time.Time) {
		// Subscribe to the continuous audio hub immediately so key-press latency
		// cannot clip speech while window/glossary lookup runs.
		capture := beginAudioCapture(hub)
		app, title := getActiveWindow()
		wk := windowKey(app, title)
		var utRules []glossaryRule
		shiftEnter := false
		if set := glossary.getSet(); set != nil {
			utRules = set.rulesFor(app, title)
			shiftEnter = set.newlineModeFor(app, title) == "shift_enter"
		}
		opts := utteranceOptions{
			shiftEnter:   shiftEnter,
			dedupStutter: *dedupStutterFlag,
			windowKey:    wk,
			startTime:    pressTime,
			capture:      capture,
			gate:         gate,
			state:        &state,
			wg:           &utteranceWG,
		}
		sess, err := startUtterance(rec, punc, vad, utRules, proc, *datasetFlag, chunkBytes, opts)
		if err != nil {
			capture.detach()
			logMsg("failed to start utterance: %v", err)
			return
		}
		active = sess
	}

	for {
		select {
		case <-ctx.Done():
			if active != nil {
				finishActive()
			}
			hub.stop()
			utteranceWG.Wait()
			logMsg("Stopped.")
			return
		case ev := <-events:
			if ev.pressed {
				if active == nil {
					pressedAt = time.Now()
					startActive(pressedAt)
					handsFree = false
				} else if *tapToggleFlag && handsFree {
					pressedAt = time.Now()
				}
			} else if active != nil {
				held := time.Duration(0)
				if !pressedAt.IsZero() {
					held = time.Since(pressedAt)
				}
				if *tapToggleFlag && !pressedAt.IsZero() && isShortTap(held) {
					if handsFree {
						finishActive()
					} else {
						handsFree = true
					}
				} else {
					finishActive()
				}
				pressedAt = time.Time{}
			}
		}
	}
}
