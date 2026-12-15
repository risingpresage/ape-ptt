package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"
)

const defaultLLMPrompt = "Fix punctuation, capitalization, and obvious speech-to-text homophones. Preserve the speaker's exact meaning and tone. Return only the cleaned text with no commentary."

// PostProcessor transforms raw/glossary-cleaned ASR text before typing.
type PostProcessor interface {
	Enabled() bool
	Process(ctx context.Context, text string) (string, error)
}

type noopProcessor struct{}

func (noopProcessor) Enabled() bool { return false }

func (noopProcessor) Process(_ context.Context, text string) (string, error) {
	return text, nil
}

// OpenAICompatProcessor calls any OpenAI-compatible /v1/chat/completions endpoint
// (local Ollama, llama-server, vLLM, LM Studio, or remote OpenAI/OpenRouter/DeepSeek/Groq).
type OpenAICompatProcessor struct {
	Endpoint string
	Model    string
	APIKey   string
	Prompt   string
	Client   *http.Client
}

type chatCompletionReq struct {
	Model       string        `json:"model"`
	Messages    []chatMessage `json:"messages"`
	Temperature float64       `json:"temperature"`
}

type chatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type chatCompletionResp struct {
	Choices []struct {
		Message chatMessage `json:"message"`
	} `json:"choices"`
}

func normalizeChatURL(raw string) string {
	u := strings.TrimRight(strings.TrimSpace(raw), "/")
	if u == "" {
		return ""
	}
	if strings.HasSuffix(u, "/chat/completions") {
		return u
	}
	return u + "/chat/completions"
}

func newPostProcessor(baseURL, model, apiKey, prompt string, timeout time.Duration) PostProcessor {
	endpoint := normalizeChatURL(baseURL)
	if endpoint == "" {
		return noopProcessor{}
	}
	if strings.TrimSpace(prompt) == "" {
		prompt = defaultLLMPrompt
	}
	if timeout <= 0 {
		timeout = 5 * time.Second
	}
	return &OpenAICompatProcessor{
		Endpoint: endpoint,
		Model:    strings.TrimSpace(model),
		APIKey:   strings.TrimSpace(apiKey),
		Prompt:   prompt,
		Client:   &http.Client{Timeout: timeout},
	}
}

func (p *OpenAICompatProcessor) Enabled() bool { return true }

func (p *OpenAICompatProcessor) Process(ctx context.Context, text string) (string, error) {
	if strings.TrimSpace(text) == "" {
		return text, nil
	}
	payload, err := json.Marshal(chatCompletionReq{
		Model: p.Model,
		Messages: []chatMessage{
			{Role: "system", Content: p.Prompt},
			{Role: "user", Content: text},
		},
		Temperature: 0,
	})
	if err != nil {
		return text, err
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, p.Endpoint, bytes.NewReader(payload))
	if err != nil {
		return text, err
	}
	req.Header.Set("Content-Type", "application/json")
	if p.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+p.APIKey)
	}

	client := p.Client
	if client == nil {
		client = &http.Client{Timeout: 5 * time.Second}
	}
	resp, err := client.Do(req)
	if err != nil {
		return text, err
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		return text, err
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return text, fmt.Errorf("llm endpoint HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(body)))
	}

	var parsed chatCompletionResp
	if err := json.Unmarshal(body, &parsed); err != nil {
		return text, err
	}
	if len(parsed.Choices) == 0 {
		return text, fmt.Errorf("llm endpoint returned no choices")
	}
	cleaned := strings.TrimSpace(parsed.Choices[0].Message.Content)
	if cleaned == "" {
		return text, fmt.Errorf("llm endpoint returned empty content")
	}
	return cleaned, nil
}
