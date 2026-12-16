package main

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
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
