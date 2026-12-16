package main

import (
	"bufio"
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"
	"unicode"

	sherpa "github.com/k2-fsa/sherpa-onnx-go/sherpa_onnx"
)

func normalizeForWER(s string) string {
	var b strings.Builder
	b.Grow(len(s))
	prevSpace := true
	runes := []rune(strings.ToLower(s))
	for i, r := range runes {
		if unicode.IsLetter(r) || unicode.IsDigit(r) {
			b.WriteRune(r)
			prevSpace = false
		} else if r == '\'' && i > 0 && i+1 < len(runes) && unicode.IsLetter(runes[i-1]) && unicode.IsLetter(runes[i+1]) {
			b.WriteRune(r)
			prevSpace = false
		} else if !prevSpace {
			b.WriteByte(' ')
			prevSpace = true
		}
	}
	return strings.TrimSpace(b.String())
}

func editDistance[T comparable](a, b []T) int {
	if len(a) == 0 {
		return len(b)
	}
	if len(b) == 0 {
		return len(a)
	}
	prev := make([]int, len(b)+1)
	curr := make([]int, len(b)+1)
	for j := range prev {
		prev[j] = j
	}
	for i := 1; i <= len(a); i++ {
		curr[0] = i
		for j := 1; j <= len(b); j++ {
			cost := 1
			if a[i-1] == b[j-1] {
				cost = 0
			}
			ins := curr[j-1] + 1
			del := prev[j] + 1
			sub := prev[j-1] + cost
			best := ins
			if del < best {
				best = del
			}
			if sub < best {
				best = sub
			}
			curr[j] = best
		}
		prev, curr = curr, prev
	}
	return prev[len(b)]
}

func computeWER(ref, hyp string) (edits, words int) {
	rw := strings.Fields(normalizeForWER(ref))
	hw := strings.Fields(normalizeForWER(hyp))
	return editDistance(rw, hw), len(rw)
}

func computeCER(ref, hyp string) (edits, chars int) {
	rc := []rune(normalizeForWER(ref))
	hc := []rune(normalizeForWER(hyp))
	return editDistance(rc, hc), len(rc)
}

func transcribeWav(
	rec *sherpa.OnlineRecognizer,
	punc *sherpa.OnlinePunctuation,
	vad *sherpa.VoiceActivityDetector,
	rules []glossaryRule,
	proc PostProcessor,
	wavPath string,
) (text string, audioSec, elapsedSec float64, err error) {
	data, err := os.ReadFile(wavPath)
	if err != nil || len(data) < 44 {
		if err == nil {
			err = fmt.Errorf("wav file too small (%d bytes)", len(data))
		}
		return "", 0, 0, err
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
	if sr <= 0 {
		return "", 0, 0, fmt.Errorf("invalid sample rate: %d", sr)
	}
	samples := pcmToFloat32(pcm)
	audioSec = float64(len(samples)) / float64(sr)

	stream := sherpa.NewOnlineStream(rec)
	defer sherpa.DeleteOnlineStream(stream)

	t0 := time.Now()
	if vad == nil {
		stream.AcceptWaveform(sr, samples)
	} else {
		gate := newVadGate(vad)
		chunk := sr * defaultChunkMs / 1000
		for off := 0; off < len(samples); off += chunk {
			end := off + chunk
			if end > len(samples) {
				end = len(samples)
			}
			if gate.feed(samples[off:end], func(c []float32) {
				stream.AcceptWaveform(sr, c)
			}) {
				for rec.IsReady(stream) {
					rec.Decode(stream)
				}
			}
		}
	}
	stream.AcceptWaveform(sr, make([]float32, sr*6/5))
	stream.InputFinished()
	for rec.IsReady(stream) {
		rec.Decode(stream)
	}
	res := rec.GetResult(stream)
	elapsedSec = time.Since(t0).Seconds()

	text = applyGlossary(res.Text, rules)
	if proc.Enabled() && strings.TrimSpace(text) != "" {
		if polished, perr := proc.Process(context.Background(), text); perr == nil {
			text = polished
		} else {
			logMsg("warning: llm post-process failed: %v", perr)
		}
	} else if endP := trailingPunct(text, punc); endP != "" {
		text = strings.TrimRight(text, " ") + endP
	}
	return text, audioSec, elapsedSec, nil
}

type benchMismatch struct {
	name string
	wer  float64
	ref  string
	hyp  string
}

func runBench(
	rec *sherpa.OnlineRecognizer,
	punc *sherpa.OnlinePunctuation,
	vad *sherpa.VoiceActivityDetector,
	rules []glossaryRule,
	proc PostProcessor,
	manifestPath string,
) int {
	f, err := os.Open(manifestPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "failed to open manifest %s: %v\n", manifestPath, err)
		return 1
	}
	defer f.Close()

	var (
		clips        int
		totalAudio   float64
		totalElapsed float64
		totalWEdits  int
		totalWords   int
		totalCEdits  int
		totalChars   int
		mismatches   []benchMismatch
	)

	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" {
			continue
		}
		var entry manifestEntry
		if err := json.Unmarshal([]byte(line), &entry); err != nil {
			logMsg("warning: skipping bad manifest line: %v", err)
			continue
		}
		hyp, audioSec, elapsedSec, err := transcribeWav(rec, punc, vad, rules, proc, entry.AudioFilepath)
		if err != nil {
			logMsg("warning: skipping %s: %v", entry.AudioFilepath, err)
			continue
		}
		clips++
		totalAudio += audioSec
		totalElapsed += elapsedSec
		we, ww := computeWER(entry.Text, hyp)
		ce, cc := computeCER(entry.Text, hyp)
		totalWEdits += we
		totalWords += ww
		totalCEdits += ce
		totalChars += cc
		if we > 0 && ww > 0 {
			mismatches = append(mismatches, benchMismatch{
				name: filepath.Base(entry.AudioFilepath),
				wer:  100.0 * float64(we) / float64(ww),
				ref:  entry.Text,
				hyp:  hyp,
			})
		}
	}
	if err := scanner.Err(); err != nil {
		fmt.Fprintf(os.Stderr, "manifest read error: %v\n", err)
		return 1
	}
	if clips == 0 {
		fmt.Fprintln(os.Stderr, "no valid clips in manifest")
		return 1
	}

	werPct := 0.0
	if totalWords > 0 {
		werPct = 100.0 * float64(totalWEdits) / float64(totalWords)
	}
	cerPct := 0.0
	if totalChars > 0 {
		cerPct = 100.0 * float64(totalCEdits) / float64(totalChars)
	}
	fmt.Printf(
		"clips=%d audio=%.2fs elapsed=%.3fs rtf=%.3f wer=%.2f%% (%d/%d) cer=%.2f%% (%d/%d)\n",
		clips, totalAudio, totalElapsed, totalElapsed/totalAudio, werPct, totalWEdits, totalWords, cerPct, totalCEdits, totalChars,
	)

	if len(mismatches) > 0 {
		sort.Slice(mismatches, func(i, j int) bool { return mismatches[i].wer > mismatches[j].wer })
		limit := len(mismatches)
		if limit > 5 {
			limit = 5
		}
		fmt.Println("top diffs:")
		for _, m := range mismatches[:limit] {
			fmt.Printf("  %s (wer=%.1f%%)\n    ref: %s\n    hyp: %s\n", m.name, m.wer, m.ref, m.hyp)
		}
	}
	return 0
}
