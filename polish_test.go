package main

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"
)

func TestNormalizeChatURL(t *testing.T) {
	cases := []struct {
		in   string
		want string
	}{
		{"", ""},
		{"http://127.0.0.1:11434/v1", "http://127.0.0.1:11434/v1/chat/completions"},
		{"http://127.0.0.1:11434/v1/", "http://127.0.0.1:11434/v1/chat/completions"},
		{"https://api.example.com/v1/chat/completions", "https://api.example.com/v1/chat/completions"},
	}
	for _, tc := range cases {
		if got := normalizeChatURL(tc.in); got != tc.want {
			t.Errorf("normalizeChatURL(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
}

func TestOpenAICompatProcessorSuccessAndAuth(t *testing.T) {
	var gotAuth string
	var gotModel string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/chat/completions" {
			t.Fatalf("unexpected path: %s", r.URL.Path)
		}
		gotAuth = r.Header.Get("Authorization")
		var req chatCompletionReq
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Fatalf("decode req: %v", err)
		}
		gotModel = req.Model
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"Building a SaaS product, LMAO."}}]}`))
	}))
	defer srv.Close()

	// With API key
	proc := newPostProcessor(srv.URL+"/v1", "gpt-4o-mini", "secret-key", "", 2*time.Second)
	if !proc.Enabled() {
		t.Fatal("expected processor to be enabled")
	}
	out, err := proc.Process(context.Background(), "building a sass product lameo")
	if err != nil {
		t.Fatalf("unexpected err: %v", err)
	}
	if out != "Building a SaaS product, LMAO." {
		t.Fatalf("got %q", out)
	}
	if gotAuth != "Bearer secret-key" {
		t.Fatalf("got auth %q, want Bearer secret-key", gotAuth)
	}
	if gotModel != "gpt-4o-mini" {
		t.Fatalf("got model %q", gotModel)
	}

	// Without API key (private local endpoint)
	localProc := newPostProcessor(srv.URL+"/v1", "llama3.2", "", "", 2*time.Second)
	_, err = localProc.Process(context.Background(), "hello")
	if err != nil {
		t.Fatalf("unexpected err: %v", err)
	}
	if gotAuth != "" {
		t.Fatalf("expected empty Authorization header for local endpoint, got %q", gotAuth)
	}
}

func TestOpenAICompatProcessorFallbackOnError(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = w.Write([]byte("boom"))
	}))
	defer srv.Close()

	proc := newPostProcessor(srv.URL+"/v1", "m", "", "", time.Second)
	raw := "keep this raw text"
	out, err := proc.Process(context.Background(), raw)
	if err == nil {
		t.Fatal("expected error on HTTP 500")
	}
	if out != raw {
		t.Fatalf("expected fallback to raw text %q, got %q", raw, out)
	}
}

func TestOpenAICompatProcessorTimeout(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		time.Sleep(150 * time.Millisecond)
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()

	proc := newPostProcessor(srv.URL+"/v1", "m", "", "", 30*time.Millisecond)
	raw := "timeout fallback"
	out, err := proc.Process(context.Background(), raw)
	if err == nil {
		t.Fatal("expected timeout error")
	}
	if out != raw {
		t.Fatalf("expected fallback to raw text %q, got %q", raw, out)
	}
}

func TestApplyGlossary(t *testing.T) {
	rules := []glossaryRule{}
	// Parse via compile helper
	for k, v := range map[string]string{"lameo": "LMAO", "open code": "opencode"} {
		rules = append(rules, compileGlossaryRule(k, v))
	}
	got := applyGlossary("I use Open Code lameo", rules)
	if got != "I use opencode LMAO" {
		t.Fatalf("got %q", got)
	}
}
