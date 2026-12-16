//go:build linux

package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"syscall"
	"time"
	"unsafe"

	"golang.org/x/sys/unix"
)

const (
	evKey          = 0x01
	externalCmdTTL = 15 * time.Second
)

func defaultPTTKeyCode() int {
	return 183 // KEY_F13
}

func defaultModelBaseDir() string {
	home, err := os.UserHomeDir()
	if err != nil {
		return "models"
	}
	return filepath.Join(home, ".local", "share", "ape-ptt", "models")
}

func defaultGlossaryDir() string {
	home, err := os.UserHomeDir()
	if err != nil {
		return "."
	}
	return filepath.Join(home, ".config", "ape-ptt")
}

func runExternal(timeout time.Duration, name string, args ...string) error {
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()
	cmd := exec.CommandContext(ctx, name, args...)
	cmd.WaitDelay = 250 * time.Millisecond
	return cmd.Run()
}

func typeText(text string) {
	if text == "" {
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), externalCmdTTL)
	defer cancel()
	cmd := exec.CommandContext(ctx, "ydotool", "type", "-d", "2", "-H", "2", "-e", "0", "-f", "-")
	cmd.WaitDelay = 250 * time.Millisecond
	cmd.Stdin = strings.NewReader(text)
	if err := cmd.Run(); err != nil {
		logMsg("warning: ydotool type failed: %v", err)
	}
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
	if err := runExternal(externalCmdTTL, "ydotool", args...); err != nil {
		logMsg("warning: ydotool key failed: %v", err)
	}
}

func sendNewline(shiftEnter bool) {
	args := []string{"key", "-d", "2"}
	if shiftEnter {
		args = append(args, "42:1", "28:1", "28:0", "42:0")
	} else {
		args = append(args, "28:1", "28:0")
	}
	if err := runExternal(externalCmdTTL, "ydotool", args...); err != nil {
		logMsg("warning: ydotool key failed: %v", err)
	}
}

type hyprActiveWindow struct {
	Class string `json:"class"`
	Title string `json:"title"`
}

func getActiveWindow() (string, string) {
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Millisecond)
	defer cancel()
	cmd := exec.CommandContext(ctx, "hyprctl", "activewindow", "-j")
	cmd.WaitDelay = 5 * time.Millisecond
	out, err := cmd.Output()
	if err != nil {
		return "", ""
	}
	var w hyprActiveWindow
	if err := json.Unmarshal(out, &w); err != nil {
		return "", ""
	}
	return strings.TrimSpace(w.Class), strings.TrimSpace(w.Title)
}

func alertMutedMic() {
	logMsg("warning: mic appears muted (no audio detected)")
	go func() {
		if err := runExternal(5*time.Second, "notify-send", "-u", "normal", "ape-ptt", "Mic appears muted (no audio detected)"); err != nil {
			logMsg("warning: notify-send failed: %v", err)
		}
	}()
}

func startAudioCapture(audioSource string) (io.ReadCloser, func(), error) {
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
		return nil, nil, err
	}
	if err := cmd.Start(); err != nil {
		return nil, nil, err
	}
	stop := func() {
		if cmd.Process != nil {
			_ = cmd.Process.Signal(syscall.SIGTERM)
		}
		done := make(chan error, 1)
		go func() { done <- cmd.Wait() }()
		select {
		case <-done:
		case <-time.After(2 * time.Second):
			if cmd.Process != nil {
				_ = cmd.Process.Kill()
			}
			<-done
		}
	}
	return stdout, stop, nil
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
