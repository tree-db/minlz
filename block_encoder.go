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

import "encoding/binary"

// BlockEncoder is a reusable, single-goroutine block encoder that owns its
// internal scratch buffers and hash tables instead of borrowing them from
// package-level sync.Pools. Retaining scratch state on the encoder avoids
// repeated multi-megabyte reallocations across garbage collection cycles.
//
// A BlockEncoder is NOT safe for concurrent use.
type BlockEncoder struct {
	level int
	simd  *simdEncoder

	// Owned scratch tables for classic non-SIMD levels
	// (LevelSuperFast, LevelFastest, LevelBalanced).
	asmTab []byte
	goU32  [2][]uint32
	goU16  [2][]uint16

	// Owned scratch buffers for EncodeDict.
	dictBuf   []byte
	dictSmall [dictSmallBlock + 5]byte
}

// NewBlockEncoder returns a reusable block encoder configured for level.
// Invalid levels are accepted here and reported by Encode, AppendEncoded, and
// EncodeDict as ErrInvalidLevel (and cause TryEncode to return nil).
func NewBlockEncoder(level int) *BlockEncoder {
	return &BlockEncoder{level: level}
}

// Level returns the compression level configured for the encoder.
func (be *BlockEncoder) Level() int {
	return be.level
}

// Reset releases all retained internal scratch buffers and hash tables so they
// can be reclaimed by the garbage collector. The encoder remains usable at its
// configured level and will reallocate buffers lazily on subsequent calls.
func (be *BlockEncoder) Reset() {
	be.simd = nil
	be.asmTab = nil
	be.goU32 = [2][]uint32{}
	be.goU16 = [2][]uint16{}
	be.dictBuf = nil
	be.dictSmall = [dictSmallBlock + 5]byte{}
}

func validBlockLevel(level int) bool {
	switch level {
	case LevelSuperFast, LevelUncompressed, LevelFastest, LevelBalanced, LevelSmallest, LevelUltra,
		LevelSuperFastSIMD, LevelFastestSIMD, LevelBalancedSIMD, LevelSmallestSIMD, LevelUltraSIMD,
		LevelSuperFastSIMD | LevelSIMDDelta, LevelFastestSIMD | LevelSIMDDelta, LevelBalancedSIMD | LevelSIMDDelta:
		return true
	}
	return false
}

func (be *BlockEncoder) getSIMD() *simdEncoder {
	if be.simd == nil {
		be.simd = &simdEncoder{ownTab: true}
	}
	return be.simd
}

func (be *BlockEncoder) ownU32(idx, n int) []uint32 {
	if cap(be.goU32[idx]) < n {
		be.goU32[idx] = make([]uint32, n)
	}
	s := be.goU32[idx][:n]
	clear(s)
	return s
}

func (be *BlockEncoder) ownU16(idx, n int) []uint16 {
	if cap(be.goU16[idx]) < n {
		be.goU16[idx] = make([]uint16, n)
	}
	s := be.goU16[idx][:n]
	clear(s)
	return s
}

func (be *BlockEncoder) encodeBlockSIMD(dst, src []byte) int {
	if len(src) <= simdMinSaving {
		return 0
	}
	return be.getSIMD().encodeBlock(dst, src, be.level, nil, nil)
}

func (be *BlockEncoder) prepDictBuf(d *Dict, src []byte) []byte {
	s0, n := len(d.content), len(src)
	if cap(be.dictBuf) < s0+n+8 {
		const align = 64 << 10
		need := s0 + n + dictPad
		want := need + need/8
		if rem := want % align; rem != 0 {
			want += align - rem
		}
		maxWant := MaxBlockSize + dictPad
		if want > maxWant {
			want = maxWant
		}
		if want < need {
			want = need
		}
		be.dictBuf = make([]byte, want)
	}
	buf := be.dictBuf[:s0+n]
	copy(buf, d.content)
	copy(buf[s0:], src)
	return buf
}

// Encode returns the encoded form of src using the encoder's configured level,
// matching package-level Encode bit-for-bit.
// The returned slice may be a sub-slice of dst if dst was large enough to hold
// the entire encoded block; otherwise a newly allocated slice is returned.
// The dst and src must not overlap. It is valid to pass a nil dst.
func (be *BlockEncoder) Encode(dst, src []byte) ([]byte, error) {
	if !validBlockLevel(be.level) {
		return nil, ErrInvalidLevel
	}
	if n := MaxEncodedLen(len(src)); n < 0 {
		return nil, ErrTooLarge
	} else if cap(dst) < n {
		dst = make([]byte, n)
	} else {
		dst = dst[:n]
	}

	if len(src) < minNonLiteralBlockSize || be.level == LevelUncompressed {
		return encodeUncompressed(dst[:0], src), nil
	}

	dst[0] = 0
	d := 1
	d += binary.PutUvarint(dst[d:], uint64(len(src)))

	var n int
	switch be.level {
	case LevelSuperFast:
		n = be.encodeBlockFast(dst[d:], src)
	case LevelFastest:
		n = be.encodeBlock(dst[d:], src)
	case LevelBalanced:
		n = be.encodeBlockBetter(dst[d:], src)
	case LevelSmallest:
		n, _ = encodeBlockBest(dst[d:], src, nil, nil, 0, 1, nil, nil)
	case LevelUltra:
		n = encodeBlockUltra(dst[d:], src)
	default:
		d = 1
		n = be.encodeBlockSIMD(dst[d:], src)
	}
	if n > 0 {
		d += n
		return dst[:d], nil
	}
	return encodeUncompressed(dst[:0], src), nil
}

// AppendEncoded appends the encoded form of src to dst, matching package-level
// AppendEncoded bit-for-bit.
// If dst has MaxEncodedLen(len(src)) spare capacity it avoids allocating the
// output buffer.
func (be *BlockEncoder) AppendEncoded(dst, src []byte) ([]byte, error) {
	if !validBlockLevel(be.level) {
		return nil, ErrInvalidLevel
	}
	wantDst := MaxEncodedLen(len(src))
	if wantDst < 0 {
		return nil, ErrTooLarge
	}
	d := len(dst)
	if cap(dst) < wantDst+d {
		dst = append(dst, make([]byte, wantDst)...)
	}
	dst = dst[:d+wantDst]
	res, err := be.Encode(dst[d:], src)
	if err != nil {
		return nil, err
	}
	if len(res) > wantDst {
		panic("overflow")
	}
	return dst[:d+len(res)], nil
}

// TryEncode returns the encoded form of src if compressible, matching
// package-level TryEncode bit-for-bit.
// If the block is incompressible, too large, or the level is invalid
// (including LevelUncompressed), nil is returned.
func (be *BlockEncoder) TryEncode(dst, src []byte) []byte {
	if n := MaxEncodedLen(len(src)); n < 0 {
		return nil
	} else if cap(dst) < n {
		dst = make([]byte, n)
	} else {
		dst = dst[:n]
	}

	if len(src) < minNonLiteralBlockSize {
		return nil
	}

	dst[0] = 0
	d := 1
	d += binary.PutUvarint(dst[d:], uint64(len(src)))

	var n int
	switch be.level {
	case LevelSuperFast:
		n = be.encodeBlockFast(dst[d:], src)
	case LevelFastest:
		n = be.encodeBlock(dst[d:], src)
	case LevelBalanced:
		n = be.encodeBlockBetter(dst[d:], src)
	case LevelSmallest:
		n, _ = encodeBlockBest(dst[d:], src, nil, nil, 0, 1, nil, nil)
	case LevelUltra:
		n = encodeBlockUltra(dst[d:], src)
	case LevelSuperFastSIMD, LevelFastestSIMD, LevelBalancedSIMD, LevelSmallestSIMD, LevelUltraSIMD,
		LevelSuperFastSIMD | LevelSIMDDelta, LevelFastestSIMD | LevelSIMDDelta, LevelBalancedSIMD | LevelSIMDDelta:
		d = 1
		n = be.encodeBlockSIMD(dst[d:], src)
	default:
		return nil
	}

	if n > 0 && d+n < len(src) {
		d += n
		return dst[:d]
	}
	return nil
}

// EncodeDict returns the encoded form of src using dictionary d and the
// encoder's configured level, matching (*Dict).Encode bit-for-bit.
// The dst and src must not overlap. It is valid to pass a nil dst.
func (be *BlockEncoder) EncodeDict(dst, src []byte, d *Dict, opts ...EncodeOption) ([]byte, error) {
	if notDict(d) {
		return nil, errDictZero
	}
	var o encodeOpts
	for _, opt := range opts {
		if err := opt(&o); err != nil {
			return nil, err
		}
	}
	switch be.level {
	case LevelSuperFast, LevelFastest, LevelBalanced, LevelSmallest, LevelUltra:
		return be.encodeMinLZDict(dst, src, d)
	case LevelSuperFastSIMD, LevelFastestSIMD, LevelBalancedSIMD, LevelSmallestSIMD, LevelUltraSIMD,
		LevelSuperFastSIMD | LevelSIMDDelta, LevelFastestSIMD | LevelSIMDDelta, LevelBalancedSIMD | LevelSIMDDelta:
		return be.encodeSIMDDict(dst, src, d)
	case LevelUncompressed:
		return be.Encode(dst, src)
	}
	return nil, ErrInvalidLevel
}

func (be *BlockEncoder) encodeSIMDDict(dst, src []byte, d *Dict) ([]byte, error) {
	if !dictBlockFits(len(d.content), len(src)) {
		return nil, ErrTooLarge
	}
	n := MaxEncodedLen(len(src))
	if cap(dst) < n {
		dst = make([]byte, n)
	}
	dst = dst[:n]
	if len(src) <= simdMinSaving {
		return encodeUncompressed(dst[:0], src), nil
	}
	buf := src
	if len(d.content) > 0 {
		buf = be.prepDictBuf(d, src)
	}
	dst[0] = 0
	if m := be.getSIMD().encodeBlock(dst[1:], buf, be.level, d, nil); m > 0 {
		return dst[:1+m], nil
	}
	return encodeUncompressed(dst[:0], src), nil
}

func (be *BlockEncoder) encodeMinLZDict(dst, src []byte, d *Dict) ([]byte, error) {
	n, s0 := len(src), len(d.content)
	if !dictBlockFits(s0, n) {
		return nil, ErrTooLarge
	}
	phrases := d.usesPhrases(be.level)
	if s0 == 0 && !phrases || n < minNonLiteralBlockSize {
		return be.Encode(dst, src)
	}
	buf := be.prepDictBuf(d, src)
	small := n < dictSmallBlock && cap(dst) < n+5
	out := dst
	switch {
	case small:
		out = be.dictSmall[:]
	case cap(dst) < n+2:
		out = make([]byte, n+5)
	}
	out = out[:min(cap(out), n+5)]
	m := d.encodeMinLZBlock(out[1:], buf, be.level, nil)
	if m == 0 || 1+m >= n+2 {
		if small {
			out = dst
		}
		return encodeUncompressed(out[:0], src), nil
	}
	out[0] = 0
	if small {
		return append(dst[:0], out[:1+m]...), nil
	}
	return out[:1+m], nil
}
