package main

import "testing"

func TestNormalizeForWER(t *testing.T) {
	cases := []struct {
		in   string
		want string
	}{
		{"Hello, world!", "hello world"},
		{"It's   working, LMAO.", "it's working lmao"},
		{"  What do we do? ", "what do we do"},
	}
	for _, tc := range cases {
		if got := normalizeForWER(tc.in); got != tc.want {
			t.Errorf("normalizeForWER(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
}

func TestComputeWER(t *testing.T) {
	if edits, words := computeWER("Hello, world!", "hello world"); edits != 0 || words != 2 {
		t.Fatalf("exact normalized match: got (%d, %d), want (0, 2)", edits, words)
	}
	if edits, words := computeWER("the quick brown fox", "the fast brown"); edits != 2 || words != 4 {
		t.Fatalf("sub+del: got (%d, %d), want (2, 4)", edits, words)
	}
}

func TestComputeCER(t *testing.T) {
	if edits, chars := computeCER("cat!", "bat"); edits != 1 || chars != 3 {
		t.Fatalf("got (%d, %d), want (1, 3)", edits, chars)
	}
}
