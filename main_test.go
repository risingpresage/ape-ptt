package main

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

func TestComputeDiff(t *testing.T) {
	cases := []struct {
		prev   string
		curr   string
		wantBS int
		wantD  string
	}{
		{"hello", "hello", 0, ""},
		{"hello", "hello world", 0, " world"},
		{"hello world", "hello there", 5, "there"},
		{"hello world", "hello", 6, ""},
		{"café", "café!", 0, "!"},
		{"café!", "café", 1, ""},
	}
	for _, tc := range cases {
		bs, d := computeDiff(tc.prev, tc.curr)
		if bs != tc.wantBS || d != tc.wantD {
			t.Errorf("computeDiff(%q, %q) = (%d, %q), want (%d, %q)", tc.prev, tc.curr, bs, d, tc.wantBS, tc.wantD)
		}
	}
}

func TestPCMToFloat32(t *testing.T) {
	pcm := make([]byte, 7) // 3 samples + 1 trailing odd byte
	binary.LittleEndian.PutUint16(pcm[0:2], uint16(0x8000))
	binary.LittleEndian.PutUint16(pcm[2:4], 0)
	binary.LittleEndian.PutUint16(pcm[4:6], 32767)
	pcm[6] = 0xFF

	out := pcmToFloat32(pcm)
	if len(out) != 3 {
		t.Fatalf("len(out) = %d, want 3", len(out))
	}
	if out[0] != -1.0 {
		t.Errorf("out[0] = %v, want -1.0", out[0])
	}
	if out[1] != 0.0 {
		t.Errorf("out[1] = %v, want 0.0", out[1])
	}
	if math.Abs(float64(out[2])-float64(32767.0/32768.0)) > 1e-6 {
		t.Errorf("out[2] = %v, want ~1.0", out[2])
	}
}

func TestWriteWavAndManifest(t *testing.T) {
	dir := t.TempDir()

	// Too short (< 0.3s) or blank text or empty dir should be skipped
	shortPCM := make([]byte, sampleRate/5*2) // 0.2s
	if err := writeWavAndManifest(dir, shortPCM, "too short"); err != nil {
		t.Fatalf("unexpected err: %v", err)
	}
	if err := writeWavAndManifest("", make([]byte, sampleRate*2), "no dir"); err != nil {
		t.Fatalf("unexpected err: %v", err)
	}
	if _, err := os.Stat(filepath.Join(dir, "manifest.jsonl")); !os.IsNotExist(err) {
		t.Fatalf("expected no manifest for skipped writes")
	}

	// Valid 0.5s clip
	pcm := make([]byte, sampleRate) // 0.5s * 16000 * 2 = 16000 bytes
	if err := writeWavAndManifest(dir, pcm, "  hello world  "); err != nil {
		t.Fatalf("writeWavAndManifest failed: %v", err)
	}

	data, err := os.ReadFile(filepath.Join(dir, "manifest.jsonl"))
	if err != nil {
		t.Fatalf("read manifest: %v", err)
	}
	var entry manifestEntry
	if err := json.Unmarshal([]byte(strings.TrimSpace(string(data))), &entry); err != nil {
		t.Fatalf("unmarshal manifest: %v", err)
	}
	if entry.Text != "hello world" {
		t.Errorf("entry.Text = %q, want %q", entry.Text, "hello world")
	}
	if entry.Duration != 0.5 {
		t.Errorf("entry.Duration = %v, want 0.5", entry.Duration)
	}
	wavBytes, err := os.ReadFile(entry.AudioFilepath)
	if err != nil {
		t.Fatalf("read wav: %v", err)
	}
	if len(wavBytes) != 44+len(pcm) {
		t.Fatalf("wav size = %d, want %d", len(wavBytes), 44+len(pcm))
	}
	if string(wavBytes[0:4]) != "RIFF" || string(wavBytes[8:12]) != "WAVE" {
		t.Fatalf("invalid WAV header")
	}
}

func TestGlossaryCacheHotReload(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "glossary.json")

	if err := os.WriteFile(path, []byte(`{"foo": "FOO"}`), 0o644); err != nil {
		t.Fatal(err)
	}
	cache := &glossaryCache{path: path}
	rules := cache.get()
	if got := applyGlossary("foo bar", rules); got != "FOO bar" {
		t.Fatalf("initial applyGlossary = %q", got)
	}

	// Update file and bump mtime
	if err := os.WriteFile(path, []byte(`{"foo": "FOO", "bar": "BAR"}`), 0o644); err != nil {
		t.Fatal(err)
	}
	future := time.Now().Add(2 * time.Second)
	if err := os.Chtimes(path, future, future); err != nil {
		t.Fatal(err)
	}
	rules = cache.get()
	if got := applyGlossary("foo bar", rules); got != "FOO BAR" {
		t.Fatalf("reloaded applyGlossary = %q", got)
	}
}

func TestLoadGlossaryDeterministicOrder(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "glossary.json")
	if err := os.WriteFile(path, []byte(`{"code": "CODE", "open code": "opencode"}`), 0o644); err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 20; i++ {
		rules := loadGlossary(path)
		if got := applyGlossary("I use open code and code", rules); got != "I use opencode and CODE" {
			t.Fatalf("iter %d: got %q", i, got)
		}
	}
}

func TestExtractTrailingPunct(t *testing.T) {
	cases := []struct {
		orig string
		punc string
		want string
	}{
		{"", "", ""},
		{"Already done.", "Already done.", ""},
		{"Already a question?", "Already a question?", ""},
		{"This needs a disclaimer", "This needs a disclaimer.", "."},
		{"What do we do", "What do we do?", "?"},
		{"Holy shit", "Holy shit!", "!"},
		{"No punct added", "No punct added", ""},
	}
	for _, tc := range cases {
		if got := extractTrailingPunct(tc.orig, tc.punc); got != tc.want {
			t.Errorf("extractTrailingPunct(%q, %q) = %q, want %q", tc.orig, tc.punc, got, tc.want)
		}
	}
}

func TestTrailingPunctFallback(t *testing.T) {
	if got := trailingPunct("This needs a disclaimer", nil); got != "." {
		t.Fatalf("statement fallback = %q, want '.'", got)
	}
	if got := trailingPunct("I meant the main domain. What do we do", nil); got != "?" {
		t.Fatalf("question fallback = %q, want '?'", got)
	}
	if got := trailingPunct("Already done.", nil); got != "" {
		t.Fatalf("already punctuated = %q, want ''", got)
	}
}

func TestPCMRingBufferWraparoundAndSnapshot(t *testing.T) {
	r := newPCMRingBuffer(8)
	if got := r.Snapshot(); got != nil {
		t.Fatalf("empty snapshot = %v, want nil", got)
	}
	r.Write([]byte("abc"))
	if got := string(r.Snapshot()); got != "abc" {
		t.Fatalf("partial snapshot = %q, want %q", got, "abc")
	}
	r.Write([]byte("defgh"))
	if got := string(r.Snapshot()); got != "abcdefgh" {
		t.Fatalf("full snapshot = %q, want %q", got, "abcdefgh")
	}
	r.Write([]byte("ij"))
	if got := string(r.Snapshot()); got != "cdefghij" {
		t.Fatalf("wrapped snapshot = %q, want %q", got, "cdefghij")
	}
	r.Write([]byte("1234567890"))
	if got := string(r.Snapshot()); got != "34567890" {
		t.Fatalf("oversized write snapshot = %q, want %q", got, "34567890")
	}
	r.Reset()
	if got := r.Snapshot(); got != nil {
		t.Fatalf("reset snapshot = %v, want nil", got)
	}
	empty := newPCMRingBuffer(0)
	empty.Write([]byte("ignored"))
	if got := empty.Snapshot(); got != nil {
		t.Fatalf("zero-capacity snapshot = %v, want nil", got)
	}
	if got := prerollBufferBytes(250); got != 8000 {
		t.Fatalf("prerollBufferBytes(250) = %d, want 8000", got)
	}
	if got := prerollBufferBytes(0); got != 0 {
		t.Fatalf("prerollBufferBytes(0) = %d, want 0", got)
	}
}

func TestGlossaryFlatAndProfiles(t *testing.T) {
	dir := t.TempDir()

	flatPath := filepath.Join(dir, "flat.json")
	if err := os.WriteFile(flatPath, []byte("{\"open code\": \"opencode\", \"code\": \"CODE\"}"), 0o644); err != nil {
		t.Fatal(err)
	}
	flat := loadGlossarySet(flatPath)
	if flat == nil {
		t.Fatal("flat glossary failed to load")
	}
	if got := applyGlossary("I use open code and code", flat.rulesFor("kitty", "bash")); got != "I use opencode and CODE" {
		t.Fatalf("flat rulesFor = %q", got)
	}
	if got := flat.newlineModeFor("discord", "#general"); got != "enter" {
		t.Fatalf("flat default newline mode = %q, want enter", got)
	}

	structPath := filepath.Join(dir, "structured.json")
	structuredJSON := `{
  "global": {
    "open code": "opencode",
    "code": "CODE",
    "sass": "SASS",
    "api": "API"
  },
  "profiles": [
    {
      "match": "(kitty|vscode|jetbrains)",
      "newline_mode": "enter",
      "rules": {
        "sass": "SaaS"
      }
    },
    {
      "match": "discord|slack",
      "newline_mode": "shift_enter",
      "rules": {
        "brb": "be right back",
        "sass": "SaaS"
      }
    }
  ]
}`
	if err := os.WriteFile(structPath, []byte(structuredJSON), 0o644); err != nil {
		t.Fatal(err)
	}
	set := loadGlossarySet(structPath)
	if set == nil {
		t.Fatal("structured glossary failed to load")
	}
	// Case-insensitive profile match against app+title; profile overrides global on conflict.
	rules := set.rulesFor("kitty", "vim - config")
	if got := applyGlossary("open code code sass api", rules); got != "opencode CODE SaaS API" {
		t.Fatalf("profiled apply = %q, want %q", got, "opencode CODE SaaS API")
	}
	if got := set.newlineModeFor("kitty", "vim - config"); got != "enter" {
		t.Fatalf("kitty newline mode = %q, want enter", got)
	}
	// Profile match can come from title as well as app.
	if got := set.newlineModeFor("firefox", "Discord - chat"); got != "shift_enter" {
		t.Fatalf("discord title newline mode = %q, want shift_enter", got)
	}
	if got := applyGlossary("brb sass", set.rulesFor("slack", "general")); got != "be right back SaaS" {
		t.Fatalf("discord/chat rules = %q", got)
	}
	// Unmatched window keeps global rules and default newline mode.
	if got := applyGlossary("sass api", set.rulesFor("someapp", "some title")); got != "SASS API" {
		t.Fatalf("global fallback rules = %q", got)
	}
	if got := set.newlineModeFor("someapp", "some title"); got != "enter" {
		t.Fatalf("global fallback newline mode = %q, want enter", got)
	}
	// Longest key must still win after profile merge.
	if got := applyGlossary("open code code", set.rulesFor("kitty", "bash")); got != "opencode CODE" {
		t.Fatalf("longest-first merge = %q", got)
	}
}

func TestSpokenMacrosAndScratchThat(t *testing.T) {
	cases := []struct {
		in   string
		want string
	}{
		{"hello new line world", "hello\nworld"},
		{"hello new paragraph world", "hello\n\nworld"},
		{"new line", "\n"},
		{"NEW PARAGRAPH", "\n\n"},
		{"new line new line", "\n\n"},
		{"hello world", "hello world"},
	}
	for _, tc := range cases {
		if got := expandSpokenMacros(tc.in); got != tc.want {
			t.Errorf("expandSpokenMacros(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}

	if !hasTrailingScratchThat("hello world scratch that") {
		t.Fatal("expected trailing scratch that to be detected")
	}
	if !hasTrailingScratchThat("scratch that.") {
		t.Fatal("expected punctuated scratch that to be detected")
	}
	if hasTrailingScratchThat("scratch that idea") {
		t.Fatal("did not expect mid-sentence scratch that to trigger")
	}
	if got := stripTrailingScratchThat("hello world scratch that"); got != "hello world" {
		t.Fatalf("stripTrailingScratchThat = %q", got)
	}
	if got := stripTrailingScratchThat("scratch that"); got != "" {
		t.Fatalf("standalone stripTrailingScratchThat = %q, want empty", got)
	}
}

func TestSmartInterUtteranceSpacing(t *testing.T) {
	now := time.Date(2026, 12, 15, 12, 0, 0, 0, time.UTC)
	window := windowKey("Helium", "Docs")
	if window != "helium|docs" {
		t.Fatalf("windowKey = %q", window)
	}
	lastEnd := now.Add(-5 * time.Second)
	if !shouldPrependSpace(now, lastEnd, window, window, false, "World") {
		t.Fatal("expected leading space within 30s in same window")
	}
	if shouldPrependSpace(now, lastEnd, window, window, true, "World") {
		t.Fatal("did not expect leading space after whitespace")
	}
	if shouldPrependSpace(now, lastEnd, window, windowKey("Discord", "Chat"), false, "World") {
		t.Fatal("did not expect leading space across different windows")
	}
	if shouldPrependSpace(now, lastEnd, window, window, false, ".next") {
		t.Fatal("did not expect leading space before punctuation")
	}
	if shouldPrependSpace(now, lastEnd, window, window, false, " World") {
		t.Fatal("did not expect leading space before existing whitespace")
	}
	if shouldPrependSpace(now, now.Add(-31*time.Second), window, window, false, "World") {
		t.Fatal("did not expect leading space after 30s")
	}
	if shouldPrependSpace(now, time.Time{}, window, window, false, "World") {
		t.Fatal("did not expect leading space without prior utterance")
	}
	if !shouldScratchPrevious(now, now.Add(-4*time.Second), window, window) {
		t.Fatal("expected standalone scratch that within 5s same window")
	}
	if shouldScratchPrevious(now, now.Add(-6*time.Second), window, window) {
		t.Fatal("did not expect standalone scratch that after 5s")
	}
	if shouldScratchPrevious(now, now.Add(-2*time.Second), window, windowKey("Other", "Win")) {
		t.Fatal("did not expect standalone scratch that in a different window")
	}
}

func TestSilentMicThresholdDetection(t *testing.T) {
	pcm := make([]byte, 8)
	binary.LittleEndian.PutUint16(pcm[0:2], uint16(10))
	binary.LittleEndian.PutUint16(pcm[2:4], uint16(0x8000))
	binary.LittleEndian.PutUint16(pcm[4:6], uint16(500))
	binary.LittleEndian.PutUint16(pcm[6:8], uint16(0xFFFE))
	if got := pcmPeakAbs(pcm); got != 32768 {
		t.Fatalf("pcmPeakAbs = %d, want 32768", got)
	}
	quiet := make([]byte, 4)
	binary.LittleEndian.PutUint16(quiet[0:2], uint16(12))
	binary.LittleEndian.PutUint16(quiet[2:4], uint16(0xFFF0)) // -16
	if got := pcmPeakAbs(quiet); got != 16 {
		t.Fatalf("pcmPeakAbs quiet = %d, want 16", got)
	}
	if got := updatePeakAbs(20, quiet); got != 20 {
		t.Fatalf("updatePeakAbs = %d, want 20", got)
	}
	if !isMutedMic(49, 1601*time.Millisecond) {
		t.Fatal("expected muted mic detection below threshold 50 held >1.5s")
	}
	if isMutedMic(50, 2*time.Second) {
		t.Fatal("peak 50 should not count as muted")
	}
	if isMutedMic(10, 1500*time.Millisecond) {
		t.Fatal("hold of exactly 1.5s should not count as >1.5s")
	}
	if isMutedMic(100, 3*time.Second) {
		t.Fatal("audible signal should not count as muted")
	}
}

func TestDedupStutter(t *testing.T) {
	cases := []struct {
		in   string
		want string
	}{
		{"the the the", "the"},
		{"I I", "I"},
		{"I think that that is fine", "I think that is fine"},
		{"kind of thing kind of thing", "kind of thing"},
		{"kind of thing kind of thing.", "kind of thing."},
		{"Hello hello.", "Hello."},
		{"The the cat sat", "The cat sat"},
		{"the cat sat on the mat", "the cat sat on the mat"},
	}
	for _, tc := range cases {
		if got := dedupStutter(tc.in); got != tc.want {
			t.Errorf("dedupStutter(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
	if !isShortTap(100 * time.Millisecond) {
		t.Fatal("expected short tap <280ms")
	}
	if isShortTap(280 * time.Millisecond) {
		t.Fatal("expected 280ms to be a hold, not a tap")
	}
}

func TestUtteranceGatePreservesOrder(t *testing.T) {
	g := newUtteranceGate()
	ids := []uint64{g.issue(), g.issue(), g.issue()}
	var (
		mu  sync.Mutex
		got []uint64
		wg  sync.WaitGroup
	)
	for _, idx := range []int{2, 0, 1} {
		id := ids[idx]
		wg.Add(1)
		go func(id uint64) {
			defer wg.Done()
			g.wait(id)
			mu.Lock()
			got = append(got, id)
			mu.Unlock()
			g.advance(id)
		}(id)
	}
	wg.Wait()
	if len(got) != 3 || got[0] != 0 || got[1] != 1 || got[2] != 2 {
		t.Fatalf("gate order = %v, want [0 1 2]", got)
	}
}

func TestAudioHubPublishCopiesActiveFrame(t *testing.T) {
	h := &audioHub{ring: newPCMRingBuffer(4)}
	_, ch, detach := h.begin()
	defer detach()
	buf := []byte{1, 2, 3, 4}
	h.publish(buf)
	buf[0] = 9 // caller reuse must not mutate queued frame
	select {
	case frame := <-ch:
		if len(frame) != 4 || frame[0] != 1 || frame[3] != 4 {
			t.Fatalf("queued frame = %v, want [1 2 3 4]", frame)
		}
	case <-time.After(time.Second):
		t.Fatal("timed out waiting for published frame")
	}
}

func TestAnalyzeLiveScratch(t *testing.T) {
	cases := []struct {
		raw        string
		segment    string
		events     int
		standalone bool
	}{
		{"hello world", "hello world", 0, false},
		{"hello scratch that", "", 1, false},
		{"hello scratch that world", "world", 1, false},
		{"hello scratch that.", "", 1, false},
		{"scratch that", "", 1, true},
		{"scratch that world", "world", 1, true},
		{"hello scratch that bar scratch that baz", "baz", 2, false},
	}
	for _, tc := range cases {
		segment, events, standalone := analyzeLiveScratch(tc.raw)
		if segment != tc.segment || events != tc.events || standalone != tc.standalone {
			t.Errorf("analyzeLiveScratch(%q) = (%q, %d, %v), want (%q, %d, %v)",
				tc.raw, segment, events, standalone, tc.segment, tc.events, tc.standalone)
		}
	}
}

func TestHandleLiveScratchResetsImmediately(t *testing.T) {
	s := &utteranceSession{
		dedup:             true,
		typeCh:            make(chan liveTypeUpdate, 4),
		windowKey:         "app|win",
		startTime:         time.Now(),
		spacingEligible:   true,
		prevWindowKey:     "app|win",
		prevEndTime:       time.Now().Add(-time.Second),
		prevInsertedRunes: 4,
	}
	s.handleLiveTranscript("hello")
	u := <-s.typeCh
	if u.reset || u.text != " hello" {
		t.Fatalf("first update = %+v, want normal text %q", u, " hello")
	}
	s.handleLiveTranscript("hello scratch that")
	u = <-s.typeCh
	if !u.reset || u.text != "" || u.extraBackspaces != 0 {
		t.Fatalf("scratch update = %+v, want immediate reset to empty", u)
	}
	s.handleLiveTranscript("hello scratch that helper")
	u = <-s.typeCh
	if u.reset || u.text != " helper" {
		t.Fatalf("post-scratch update = %+v, want normal text %q", u, " helper")
	}
	// A later scratch whose replacement shares the old prefix must still force a reset.
	s.handleLiveTranscript("hello scratch that helper scratch that helper there")
	u = <-s.typeCh
	if !u.reset || u.text != " helper there" {
		t.Fatalf("second scratch update = %+v, want reset with text %q", u, " helper there")
	}
	s.handleLiveTranscript("hello scratch that helper scratch that helper there")
	u = <-s.typeCh
	if u.reset || u.text != " helper there" {
		t.Fatalf("continuation update = %+v, want normal text %q", u, " helper there")
	}
}

func TestHandleStandaloneScratchDeletesPreviousImmediately(t *testing.T) {
	now := time.Now()
	s := &utteranceSession{
		dedup:             true,
		typeCh:            make(chan liveTypeUpdate, 4),
		windowKey:         "app|win",
		startTime:         now,
		prevWindowKey:     "app|win",
		prevEndTime:       now.Add(-time.Second),
		prevInsertedRunes: 7,
	}
	s.handleLiveTranscript("scratch that")
	u := <-s.typeCh
	if !u.reset || u.text != "" || u.extraBackspaces != 7 {
		t.Fatalf("standalone scratch update = %+v, want reset with 7 extra backspaces", u)
	}
	if !s.scratchedPreviousLive {
		t.Fatal("expected scratchedPreviousLive to be set")
	}
}

func TestMergeLiveUpdatesPreservesResetActions(t *testing.T) {
	normal := liveTypeUpdate{text: "hello"}
	reset := liveTypeUpdate{text: "", reset: true}
	if got := mergeLiveUpdates(normal, reset); !got.reset || got.text != "" {
		t.Fatalf("merge normal+reset = %+v", got)
	}
	pending := liveTypeUpdate{text: "", reset: true, extraBackspaces: 5}
	if got := mergeLiveUpdates(pending, normal); !got.reset || got.extraBackspaces != 5 || got.text != "hello" {
		t.Fatalf("merge reset+normal = %+v", got)
	}
	pending = liveTypeUpdate{text: "a", reset: true, extraBackspaces: 3}
	next := liveTypeUpdate{text: "b", reset: true}
	if got := mergeLiveUpdates(pending, next); !got.reset || got.extraBackspaces != 3 || got.text != "b" {
		t.Fatalf("merge reset+reset = %+v", got)
	}
}
