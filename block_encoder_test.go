// Copyright 2026 MinIO Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package minlz

import (
	"bytes"
	"errors"
	"fmt"
	"math/rand"
	"runtime"
	"testing"
)

func allValidBlockLevels() []int {
	return []int{
		LevelUncompressed,
		LevelSuperFast,
		LevelFastest,
		LevelBalanced,
		LevelSmallest,
		LevelUltra,
		LevelSuperFastSIMD,
		LevelFastestSIMD,
		LevelBalancedSIMD,
		LevelSmallestSIMD,
		LevelUltraSIMD,
		LevelSuperFastSIMD | LevelSIMDDelta,
		LevelFastestSIMD | LevelSIMDDelta,
		LevelBalancedSIMD | LevelSIMDDelta,
	}
}

func makeBlockTestPayload(seed int64, n int, incompressible bool) []byte {
	rng := rand.New(rand.NewSource(seed))
	if incompressible {
		b := make([]byte, n)
		rng.Read(b)
		return b
	}
	return genEncText(rng, n)
}

func TestBlockEncoderParity(t *testing.T) {
	sizes := []int{0, 1, 15, 16, 64, 64 << 10, 256 << 10}
	largePayload := makeBlockTestPayload(42, 2520<<10, false)
	payloads := make(map[int][2][]byte, len(sizes))
	for _, sz := range sizes {
		payloads[sz] = [2][]byte{
			makeBlockTestPayload(int64(sz+1), sz, false),
			makeBlockTestPayload(int64(sz+1000003), sz, true),
		}
	}

	for _, level := range allValidBlockLevels() {
		be := NewBlockEncoder(level)
		if got := be.Level(); got != level {
			t.Fatalf("level %d: Level() = %d", level, got)
		}
		var dstBE, dstPkg []byte

		for _, sz := range sizes {
			if (level == LevelUltra || level == LevelUltraSIMD) && sz > 64<<10 {
				continue
			}
			for kind, src := range payloads[sz] {
				want, err := Encode(dstPkg[:0], src, level)
				if err != nil {
					t.Fatalf("level %d sz %d kind %d: Encode err: %v", level, sz, kind, err)
				}
				dstPkg = want
				got, err := be.Encode(dstBE[:0], src)
				if err != nil {
					t.Fatalf("level %d sz %d kind %d: BlockEncoder.Encode err: %v", level, sz, kind, err)
				}
				dstBE = got
				if !bytes.Equal(got, want) {
					t.Fatalf("level %d sz %d kind %d: Encode mismatch (got %d bytes, want %d bytes)", level, sz, kind, len(got), len(want))
				}

				prefix := []byte("prefix-hdr:")
				wantApp, err := AppendEncoded(append([]byte(nil), prefix...), src, level)
				if err != nil {
					t.Fatalf("level %d sz %d kind %d: AppendEncoded err: %v", level, sz, kind, err)
				}
				gotApp, err := be.AppendEncoded(append([]byte(nil), prefix...), src)
				if err != nil {
					t.Fatalf("level %d sz %d kind %d: BlockEncoder.AppendEncoded err: %v", level, sz, kind, err)
				}
				if !bytes.Equal(gotApp, wantApp) {
					t.Fatalf("level %d sz %d kind %d: AppendEncoded mismatch", level, sz, kind)
				}

				wantTry := TryEncode(nil, src, level)
				gotTry := be.TryEncode(nil, src)
				if (wantTry == nil) != (gotTry == nil) || !bytes.Equal(gotTry, wantTry) {
					t.Fatalf("level %d sz %d kind %d: TryEncode mismatch (got nil=%v len=%d, want nil=%v len=%d)",
						level, sz, kind, gotTry == nil, len(gotTry), wantTry == nil, len(wantTry))
				}
			}
		}

		// Also verify 2.52 MB payload parity on all non-Ultra/Smallest levels.
		if level != LevelSmallest && level != LevelSmallestSIMD && level != LevelUltra && level != LevelUltraSIMD {
			want, err := Encode(nil, largePayload, level)
			if err != nil {
				t.Fatalf("level %d 2.52MB: Encode err: %v", level, err)
			}
			got, err := be.Encode(nil, largePayload)
			if err != nil {
				t.Fatalf("level %d 2.52MB: BlockEncoder.Encode err: %v", level, err)
			}
			if !bytes.Equal(got, want) {
				t.Fatalf("level %d 2.52MB: Encode mismatch (got %d bytes, want %d bytes)", level, len(got), len(want))
			}
		}
	}
}

func TestBlockEncoderInvalidLevel(t *testing.T) {
	src := makeBlockTestPayload(7, 4096, false)
	d, err := NewDict(src[:1024], -1)
	if err != nil {
		t.Fatal(err)
	}
	invalid := []int{-2, 10, 99, LevelSIMDDelta, LevelBalanced | LevelSIMDDelta, LevelSmallestSIMD | LevelSIMDDelta}
	for _, level := range invalid {
		be := NewBlockEncoder(level)
		if _, err := be.Encode(nil, src); !errors.Is(err, ErrInvalidLevel) {
			t.Errorf("level %d: Encode got %v, want ErrInvalidLevel", level, err)
		}
		if _, err := be.Encode(nil, nil); !errors.Is(err, ErrInvalidLevel) {
			t.Errorf("level %d (empty): Encode got %v, want ErrInvalidLevel", level, err)
		}
		if _, err := be.AppendEncoded(nil, src); !errors.Is(err, ErrInvalidLevel) {
			t.Errorf("level %d: AppendEncoded got %v, want ErrInvalidLevel", level, err)
		}
		if got := be.TryEncode(nil, src); got != nil {
			t.Errorf("level %d: TryEncode got %d bytes, want nil", level, len(got))
		}
		if _, err := be.EncodeDict(nil, src, d); !errors.Is(err, ErrInvalidLevel) {
			t.Errorf("level %d: EncodeDict got %v, want ErrInvalidLevel", level, err)
		}
	}

	// Zero and nil Dict checks.
	be := NewBlockEncoder(LevelFastestSIMD)
	if _, err := be.EncodeDict(nil, src, nil); err == nil {
		t.Errorf("EncodeDict(nil dict): got nil err, want error")
	}
	if _, err := be.EncodeDict(nil, src, &Dict{}); err == nil {
		t.Errorf("EncodeDict(zero dict): got nil err, want error")
	}
}

func TestBlockEncoderDictParity(t *testing.T) {
	rng := rand.New(rand.NewSource(99))
	// Build a prefix-only dictionary via NewDict.
	prefixContent := genEncText(rng, 16<<10)
	prefixDict, err := NewDict(prefixContent, 1024)
	if err != nil {
		t.Fatal(err)
	}

	// Build a full v1.2 dictionary with content + tables + phrases via BuildDicts.
	samples := make([][]byte, 16)
	for i := range samples {
		samples[i] = genEncText(rand.New(rand.NewSource(int64(200+i))), 4096)
	}
	built, err := BuildDicts(samples, []int{LevelFastestSIMD},
		DictBuildContentSize(4096),
		DictBuildPhrases(64),
		DictBuildTables(4),
		DictBuildEffort(1),
		DictBuildConcurrency(1),
	)
	if err != nil {
		t.Fatalf("BuildDicts: %v", err)
	}
	fullDict := built[0].Dict

	dicts := []struct {
		name string
		d    *Dict
	}{
		{"prefix", prefixDict},
		{"full", fullDict},
	}

	inputs := [][]byte{
		nil,
		[]byte("tiny"),
		makeBlockTestPayload(301, 128, false),
		makeBlockTestPayload(302, 4096, false),
		makeBlockTestPayload(303, 64<<10, false),
		makeBlockTestPayload(304, 128<<10, false),
		makeBlockTestPayload(305, 8192, true),
	}

	for _, dc := range dicts {
		for _, level := range allValidBlockLevels() {
			be := NewBlockEncoder(level)
			var dstBE []byte
			for idx, src := range inputs {
				if (level == LevelUltra || level == LevelUltraSIMD) && len(src) > 4096 {
					continue
				}
				want, err := dc.d.Encode(nil, src, level)
				if err != nil {
					t.Fatalf("dict=%s level=%d in=%d: Dict.Encode err: %v", dc.name, level, idx, err)
				}
				got, err := be.EncodeDict(dstBE[:0], src, dc.d)
				if err != nil {
					t.Fatalf("dict=%s level=%d in=%d: BlockEncoder.EncodeDict err: %v", dc.name, level, idx, err)
				}
				dstBE = got
				if !bytes.Equal(got, want) {
					t.Fatalf("dict=%s level=%d in=%d: EncodeDict mismatch (got %d bytes, want %d bytes)",
						dc.name, level, idx, len(got), len(want))
				}
				dec, err := dc.d.Decode(nil, got)
				if err != nil || !bytes.Equal(dec, src) {
					t.Fatalf("dict=%s level=%d in=%d: Dict.Decode mismatch (err=%v)", dc.name, level, idx, err)
				}
			}
		}
	}
}

func TestBlockEncoderZeroAllocAcrossGC(t *testing.T) {
	levels := []struct {
		name  string
		level int
	}{
		{"SuperFast", LevelSuperFast},
		{"Fastest", LevelFastest},
		{"Balanced", LevelBalanced},
		{"SuperFastSIMD", LevelSuperFastSIMD},
		{"FastestSIMD", LevelFastestSIMD},
		{"BalancedSIMD", LevelBalancedSIMD},
	}

	// Build base compressible payloads large enough for +1 KiB varlen_mixed steps.
	const smallBase = 48 << 10
	const largeBase = 2520 << 10
	const steps = 16
	const stepSize = 1 << 10

	smallMaster := makeBlockTestPayload(777, smallBase+steps*stepSize, false)
	largeMaster := makeBlockTestPayload(888, largeBase+steps*stepSize, false)

	for _, tc := range levels {
		t.Run(tc.name, func(t *testing.T) {
			for _, regime := range []struct {
				name   string
				base   int
				master []byte
			}{
				{"64KiB_varlen", smallBase, smallMaster},
				{"2.52MB_varlen", largeBase, largeMaster},
			} {
				be := NewBlockEncoder(tc.level)
				dst := make([]byte, MaxEncodedLen(len(regime.master)))

				// Warm up on the base size so owned buffers/tables are allocated once
				// with headroom.
				warm, err := be.Encode(dst[:0], regime.master[:regime.base])
				if err != nil {
					t.Fatalf("%s warmup: %v", regime.name, err)
				}
				wantWarm, err := Encode(nil, regime.master[:regime.base], tc.level)
				if err != nil {
					t.Fatalf("%s pkg warmup: %v", regime.name, err)
				}
				if !bytes.Equal(warm, wantWarm) {
					t.Fatalf("%s warmup parity mismatch", regime.name)
				}

				step := 0
				allocs := testing.AllocsPerRun(steps, func() {
					runtime.GC()
					sz := regime.base + (step%steps)*stepSize
					step++
					var encErr error
					_, encErr = be.Encode(dst[:0], regime.master[:sz])
					if encErr != nil {
						t.Fatalf("%s encode sz=%d: %v", regime.name, sz, encErr)
					}
				})
				if allocs != 0 {
					t.Errorf("%s (%s): got %.1f allocs/op across GC with +1KiB varlen steps, want 0",
						tc.name, regime.name, allocs)
				}

				// Verify Reset() drops all retained state and re-encodes identically.
				be.Reset()
				if be.simd != nil || be.asmTab != nil || be.dictBuf != nil ||
					be.goU32[0] != nil || be.goU32[1] != nil ||
					be.goU16[0] != nil || be.goU16[1] != nil {
					t.Fatalf("%s: Reset() did not drop all retained buffers", tc.name)
				}
				afterReset, err := be.Encode(dst[:0], regime.master[:regime.base])
				if err != nil {
					t.Fatalf("%s after Reset: %v", regime.name, err)
				}
				if !bytes.Equal(afterReset, wantWarm) {
					t.Fatalf("%s after Reset: output mismatch", tc.name)
				}
				t.Logf("%s/%s: %.1f allocs/op across GC (+1KiB varlen steps)", tc.name, regime.name, allocs)
			}
		})
	}
}

func BenchmarkBlockEncoderSteadyState(b *testing.B) {
	src := makeBlockTestPayload(12345, 2520<<10, false)
	dst := make([]byte, MaxEncodedLen(len(src)))
	for _, level := range []int{LevelFastest, LevelFastestSIMD, LevelBalancedSIMD} {
		b.Run(fmt.Sprintf("level=%d", level), func(b *testing.B) {
			be := NewBlockEncoder(level)
			if _, err := be.Encode(dst[:0], src); err != nil {
				b.Fatal(err)
			}
			b.ReportAllocs()
			b.SetBytes(int64(len(src)))
			b.ResetTimer()
			for b.Loop() {
				if _, err := be.Encode(dst[:0], src); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
