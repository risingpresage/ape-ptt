//go:build windows

package main

import (
	"context"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"
	"unicode/utf16"
	"unsafe"

	"golang.org/x/sys/windows"
)

var (
	user32                       = windows.NewLazySystemDLL("user32.dll")
	procGetAsyncKeyState         = user32.NewProc("GetAsyncKeyState")
	procSendInput                = user32.NewProc("SendInput")
	procGetForegroundWindow      = user32.NewProc("GetForegroundWindow")
	procGetWindowThreadProcessId = user32.NewProc("GetWindowThreadProcessId")
	procGetWindowTextW           = user32.NewProc("GetWindowTextW")
	procMessageBeep              = user32.NewProc("MessageBeep")

	winmm                   = windows.NewLazySystemDLL("winmm.dll")
	procWaveInOpen          = winmm.NewProc("waveInOpen")
	procWaveInPrepareHeader = winmm.NewProc("waveInPrepareHeader")
	procWaveInUnprepareHdr  = winmm.NewProc("waveInUnprepareHeader")
	procWaveInAddBuffer     = winmm.NewProc("waveInAddBuffer")
	procWaveInStart         = winmm.NewProc("waveInStart")
	procWaveInStop          = winmm.NewProc("waveInStop")
	procWaveInReset         = winmm.NewProc("waveInReset")
	procWaveInClose         = winmm.NewProc("waveInClose")
)

const (
	inputKeyboard   = 1
	keyeventfKeyUp  = 0x0002
	keyeventfUni    = 0x0004
	vkBack          = 0x08
	vkReturn        = 0x0D
	vkShift         = 0x10
	waveMapper      = 0xFFFFFFFF
	waveFormatPCM   = 1
	callbackEvent   = 0x00050000
	whdrDone        = 0x00000001
	numWaveBuffers  = 4
	waveBufferBytes = 5120 // 160ms @ 16kHz s16le mono
	captureStall    = 3 * time.Second
)

type winKeybdInput struct {
	WVk         uint16
	WScan       uint16
	DwFlags     uint32
	Time        uint32
	DwExtraInfo uintptr
}

type winInput struct {
	Type uint32
	_    uint32
	Ki   winKeybdInput
	_    [8]byte
}

type waveFormatEx struct {
	WFormatTag      uint16
	NChannels       uint16
	NSamplesPerSec  uint32
	NAvgBytesPerSec uint32
	NBlockAlign     uint16
	WBitsPerSample  uint16
	CbSize          uint16
}

type waveHdr struct {
	LpData          uintptr
	DwBufferLength  uint32
	DwBytesRecorded uint32
	DwUser          uintptr
	DwFlags         uint32
	DwLoops         uint32
	LpNext          uintptr
	Reserved        uintptr
}

// Compile-time ABI size assertions for amd64 Windows.
var (
	_ [40]byte = [unsafe.Sizeof(winInput{})]byte{}
	_ [16]byte = [unsafe.Offsetof(waveFormatEx{}.CbSize)]byte{}
	_ [20]byte = [unsafe.Sizeof(waveFormatEx{})]byte{}
	_ [48]byte = [unsafe.Sizeof(waveHdr{})]byte{}
)

func defaultPTTKeyCode() int {
	return 0x7C // VK_F13
}

func defaultModelBaseDir() string {
	if local := os.Getenv("LOCALAPPDATA"); local != "" {
		return filepath.Join(local, "ape-ptt", "models")
	}
	cfg, err := os.UserConfigDir()
	if err != nil {
		return "models"
	}
	return filepath.Join(cfg, "ape-ptt", "models")
}

func defaultGlossaryDir() string {
	cfg, err := os.UserConfigDir()
	if err != nil {
		return "."
	}
	return filepath.Join(cfg, "ape-ptt")
}

func sendInputs(inputs []winInput) {
	if len(inputs) == 0 {
		return
	}
	_, _, _ = procSendInput.Call(
		uintptr(len(inputs)),
		uintptr(unsafe.Pointer(&inputs[0])),
		unsafe.Sizeof(inputs[0]),
	)
}

func typeText(text string) {
	if text == "" {
		return
	}
	units := utf16.Encode([]rune(text))
	inputs := make([]winInput, 0, len(units)*2)
	for _, u := range units {
		inputs = append(inputs,
			winInput{
				Type: inputKeyboard,
				Ki:   winKeybdInput{WScan: u, DwFlags: keyeventfUni},
			},
			winInput{
				Type: inputKeyboard,
				Ki:   winKeybdInput{WScan: u, DwFlags: keyeventfUni | keyeventfKeyUp},
			},
		)
	}
	sendInputs(inputs)
}

func sendBackspaces(count int) {
	if count <= 0 {
		return
	}
	inputs := make([]winInput, 0, count*2)
	for i := 0; i < count; i++ {
		inputs = append(inputs,
			winInput{
				Type: inputKeyboard,
				Ki:   winKeybdInput{WVk: vkBack},
			},
			winInput{
				Type: inputKeyboard,
				Ki:   winKeybdInput{WVk: vkBack, DwFlags: keyeventfKeyUp},
			},
		)
	}
	sendInputs(inputs)
}

func sendNewline(shiftEnter bool) {
	var inputs []winInput
	if shiftEnter {
		inputs = append(inputs,
			winInput{Type: inputKeyboard, Ki: winKeybdInput{WVk: vkShift}},
			winInput{Type: inputKeyboard, Ki: winKeybdInput{WVk: vkReturn}},
			winInput{Type: inputKeyboard, Ki: winKeybdInput{WVk: vkReturn, DwFlags: keyeventfKeyUp}},
			winInput{Type: inputKeyboard, Ki: winKeybdInput{WVk: vkShift, DwFlags: keyeventfKeyUp}},
		)
	} else {
		inputs = append(inputs,
			winInput{Type: inputKeyboard, Ki: winKeybdInput{WVk: vkReturn}},
			winInput{Type: inputKeyboard, Ki: winKeybdInput{WVk: vkReturn, DwFlags: keyeventfKeyUp}},
		)
	}
	sendInputs(inputs)
}

func getActiveWindow() (string, string) {
	type windowInfo struct {
		app   string
		title string
	}
	resultCh := make(chan windowInfo, 1)
	go func() {
		info := windowInfo{}
		hwnd, _, _ := procGetForegroundWindow.Call()
		if hwnd != 0 {
			var pid uint32
			_, _, _ = procGetWindowThreadProcessId.Call(hwnd, uintptr(unsafe.Pointer(&pid)))
			if pid != 0 {
				h, err := windows.OpenProcess(windows.PROCESS_QUERY_LIMITED_INFORMATION, false, pid)
				if err == nil {
					buf := make([]uint16, 1024)
					size := uint32(len(buf))
					if err := windows.QueryFullProcessImageName(h, 0, &buf[0], &size); err == nil && size > 0 {
						info.app = strings.TrimSpace(filepath.Base(windows.UTF16ToString(buf[:size])))
					}
					_ = windows.CloseHandle(h)
				}
			}
			titleBuf := make([]uint16, 512)
			n, _, _ := procGetWindowTextW.Call(hwnd, uintptr(unsafe.Pointer(&titleBuf[0])), uintptr(len(titleBuf)))
			if n > 0 && int(n) <= len(titleBuf) {
				info.title = strings.TrimSpace(windows.UTF16ToString(titleBuf[:int(n)]))
			}
		}
		resultCh <- info
	}()
	select {
	case info := <-resultCh:
		return info.app, info.title
	case <-time.After(30 * time.Millisecond):
		return "", ""
	}
}

func alertMutedMic() {
	logMsg("warning: mic appears muted (no audio detected)")
	go func() {
		_, _, _ = procMessageBeep.Call(uintptr(0xFFFFFFFF))
	}()
}

func startAudioCapture(_ string) (io.ReadCloser, func(), error) {
	ev, err := windows.CreateEvent(nil, 0, 0, nil)
	if err != nil {
		return nil, nil, fmt.Errorf("CreateEvent: %w", err)
	}

	wfx := waveFormatEx{
		WFormatTag:      waveFormatPCM,
		NChannels:       1,
		NSamplesPerSec:  sampleRate,
		NAvgBytesPerSec: sampleRate * 2,
		NBlockAlign:     2,
		WBitsPerSample:  16,
	}

	var hWaveIn uintptr
	r1, _, _ := procWaveInOpen.Call(
		uintptr(unsafe.Pointer(&hWaveIn)),
		uintptr(waveMapper),
		uintptr(unsafe.Pointer(&wfx)),
		uintptr(ev),
		0,
		uintptr(callbackEvent),
	)
	if r1 != 0 {
		_ = windows.CloseHandle(ev)
		return nil, nil, fmt.Errorf("waveInOpen failed: mmresult=%d", r1)
	}

	bufs := make([][]byte, numWaveBuffers)
	hdrs := make([]waveHdr, numWaveBuffers)
	for i := 0; i < numWaveBuffers; i++ {
		bufs[i] = make([]byte, waveBufferBytes)
		hdrs[i] = waveHdr{
			LpData:         uintptr(unsafe.Pointer(&bufs[i][0])),
			DwBufferLength: waveBufferBytes,
		}
		if r, _, _ := procWaveInPrepareHeader.Call(hWaveIn, uintptr(unsafe.Pointer(&hdrs[i])), unsafe.Sizeof(hdrs[i])); r != 0 {
			_, _, _ = procWaveInClose.Call(hWaveIn)
			_ = windows.CloseHandle(ev)
			return nil, nil, fmt.Errorf("waveInPrepareHeader failed: mmresult=%d", r)
		}
		if r, _, _ := procWaveInAddBuffer.Call(hWaveIn, uintptr(unsafe.Pointer(&hdrs[i])), unsafe.Sizeof(hdrs[i])); r != 0 {
			_, _, _ = procWaveInClose.Call(hWaveIn)
			_ = windows.CloseHandle(ev)
			return nil, nil, fmt.Errorf("waveInAddBuffer failed: mmresult=%d", r)
		}
	}

	if r, _, _ := procWaveInStart.Call(hWaveIn); r != 0 {
		_, _, _ = procWaveInClose.Call(hWaveIn)
		_ = windows.CloseHandle(ev)
		return nil, nil, fmt.Errorf("waveInStart failed: mmresult=%d", r)
	}

	pr, pw := io.Pipe()
	stopCh := make(chan struct{})
	doneCh := make(chan struct{})

	go func() {
		defer close(doneCh)
		defer pw.Close()
		lastData := time.Now()
		for {
			select {
			case <-stopCh:
				return
			default:
			}
			waitRes, _ := windows.WaitForSingleObject(ev, 200)
			gotData := false
			if waitRes == windows.WAIT_OBJECT_0 {
				for i := 0; i < numWaveBuffers; i++ {
					if hdrs[i].DwFlags&whdrDone == 0 {
						continue
					}
					gotData = true
					if n := int(hdrs[i].DwBytesRecorded); n > 0 {
						if _, werr := pw.Write(bufs[i][:n]); werr != nil {
							return
						}
					}
					hdrs[i].DwFlags &^= whdrDone
					hdrs[i].DwBytesRecorded = 0
					select {
					case <-stopCh:
						return
					default:
						_, _, _ = procWaveInAddBuffer.Call(hWaveIn, uintptr(unsafe.Pointer(&hdrs[i])), unsafe.Sizeof(hdrs[i]))
					}
				}
			}
			if gotData {
				lastData = time.Now()
			} else if time.Since(lastData) > captureStall {
				return
			}
		}
	}()

	var stopOnce sync.Once
	stop := func() {
		stopOnce.Do(func() {
			close(stopCh)
			_, _, _ = procWaveInStop.Call(hWaveIn)
			_, _, _ = procWaveInReset.Call(hWaveIn)
			_ = windows.SetEvent(ev)
			<-doneCh
			for i := 0; i < numWaveBuffers; i++ {
				_, _, _ = procWaveInUnprepareHdr.Call(hWaveIn, uintptr(unsafe.Pointer(&hdrs[i])), unsafe.Sizeof(hdrs[i]))
			}
			_, _, _ = procWaveInClose.Call(hWaveIn)
			_ = windows.CloseHandle(ev)
		})
	}
	return pr, stop, nil
}

func startInputWatcher(ctx context.Context, keyCode int, out chan<- keyEvent) func() {
	logMsg("Listening for Win32 VK code=%d (0x%X).", keyCode, keyCode)
	go func() {
		ticker := time.NewTicker(15 * time.Millisecond)
		defer ticker.Stop()
		pressed := false
		for {
			select {
			case <-ctx.Done():
				return
			case <-ticker.C:
				ret, _, _ := procGetAsyncKeyState.Call(uintptr(keyCode))
				down := (uint16(ret) & 0x8000) != 0
				if down != pressed {
					pressed = down
					select {
					case out <- keyEvent{pressed: pressed}:
					case <-ctx.Done():
						return
					}
				}
			}
		}
	}()
	return func() {}
}
