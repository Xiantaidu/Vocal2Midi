from collections import Counter
from difflib import SequenceMatcher
from enum import IntEnum
from typing import List, Tuple, Optional


class EditOperation(IntEnum):
    MATCH = 0
    SUBSTITUTE = 1
    DELETE = 2
    INSERT = 3


class SequenceAligner:
    OVERLAP_THRESHOLD = 0.3

    def __init__(self, deletion_cost: int = 1, insertion_cost: int = 1, substitution_cost: int = 1) -> None:
        self.deletion_cost = deletion_cost
        self.insertion_cost = insertion_cost
        self.substitution_cost = substitution_cost

    def _substitution_cost_between(self, a: str, b: str) -> float:
        """Graduated syllable substitution cost based on phonetic string similarity.

        Exact matches cost 0.0; close syllables (e.g. ``xin``/``xing``, ``yi``/``yu``)
        cost less than unrelated syllables, bounded by ``self.substitution_cost``.
        """
        if a == b:
            return 0.0
        base = float(self.substitution_cost)
        if not a or not b:
            return base
        ratio = SequenceMatcher(None, a, b).ratio()
        if ratio >= 0.7:
            return base * 0.35
        if ratio >= 0.5:
            return base * 0.65
        return base

    def compute_alignment(self, seq1: List[str], seq2: List[str]) -> Tuple[float, List[str], List[str]]:
        len1, len2 = len(seq1), len(seq2)

        dp = [[0.0] * (len2 + 1) for _ in range(len1 + 1)]
        bt = [[EditOperation.MATCH] * (len2 + 1) for _ in range(len1 + 1)]

        for i in range(1, len1 + 1):
            dp[i][0] = float(i * self.deletion_cost)
            bt[i][0] = EditOperation.DELETE

        for j in range(1, len2 + 1):
            dp[0][j] = float(j * self.insertion_cost)
            bt[0][j] = EditOperation.INSERT

        for i in range(1, len1 + 1):
            s1_char = seq1[i - 1]
            for j in range(1, len2 + 1):
                s2_char = seq2[j - 1]

                if s1_char == s2_char:
                    dp[i][j] = dp[i - 1][j - 1]
                    bt[i][j] = EditOperation.MATCH
                else:
                    sub_cost = dp[i - 1][j - 1] + self._substitution_cost_between(s1_char, s2_char)
                    del_cost = dp[i - 1][j] + self.deletion_cost
                    ins_cost = dp[i][j - 1] + self.insertion_cost

                    min_cost = sub_cost
                    op = EditOperation.SUBSTITUTE
                    if del_cost < min_cost:
                        min_cost = del_cost
                        op = EditOperation.DELETE
                    if ins_cost < min_cost:
                        min_cost = ins_cost
                        op = EditOperation.INSERT

                    dp[i][j] = min_cost
                    bt[i][j] = op

        aligned1, aligned2 = self._backtrack(seq1, seq2, bt)
        return dp[len1][len2], aligned1, aligned2

    @staticmethod
    def _backtrack(seq1: List[str], seq2: List[str],
                   bt: List[List[EditOperation]]) -> Tuple[List[str], List[str]]:
        i, j = len(seq1), len(seq2)
        max_len = i + j
        res1: List[Optional[str]] = [None] * max_len
        res2: List[Optional[str]] = [None] * max_len
        idx = max_len - 1

        while i > 0 or j > 0:
            if i > 0 and j > 0:
                op = bt[i][j]
                if op in (EditOperation.MATCH, EditOperation.SUBSTITUTE):
                    res1[idx] = seq1[i - 1]
                    res2[idx] = seq2[j - 1]
                    i -= 1
                    j -= 1
                elif op == EditOperation.DELETE:
                    res1[idx] = seq1[i - 1]
                    res2[idx] = "-"
                    i -= 1
                else:  # INSERT
                    res1[idx] = "-"
                    res2[idx] = seq2[j - 1]
                    j -= 1
            elif i > 0:
                res1[idx] = seq1[i - 1]
                res2[idx] = "-"
                i -= 1
            else:  # j > 0
                res1[idx] = "-"
                res2[idx] = seq2[j - 1]
                j -= 1
            idx -= 1

        start = idx + 1
        return res1[start:], res2[start:]  # type: ignore

    @staticmethod
    def compute_lcs_length(seq1: List[str], seq2: List[str]) -> int:
        if len(seq1) < len(seq2):
            seq1, seq2 = seq2, seq1
        m, n = len(seq1), len(seq2)

        prev = [0] * (n + 1)
        curr = [0] * (n + 1)

        for i in range(1, m + 1):
            c1 = seq1[i - 1]
            for j in range(1, n + 1):
                if c1 == seq2[j - 1]:
                    curr[j] = prev[j - 1] + 1
                else:
                    curr[j] = max(prev[j], curr[j - 1])
            prev, curr = curr, prev

        return prev[n]

    def _start_prior_cost(
            self,
            start: int,
            hint_start: Optional[int],
            input_len: int,
    ) -> float:
        """Bidirectional monotonic start-position prior around ``hint_start``.

        Placed directly into ``dp[0][j]`` of the semi-global DP so that the
        optimal path minimizes ``edit_cost + start_prior_cost(start)`` globally:
        - Slightly rewards continuing right after the previous chunk cursor.
        - Penalizes backward re-eating (overlapping the previous chunk).
        - Applies a bounded graduated penalty to far forward/backward jumps so
          1-2 ASR errors in an early chorus do not jump +100 tokens to a later
          identical chorus, while genuine large skips remain possible.
        """
        if hint_start is None:
            return 0.0
        delta = start - hint_start
        if 0 <= delta <= 12:
            return -0.20
        near_forward = max(input_len, 24)
        if 12 < delta <= near_forward:
            return 0.015 * (delta - 12)
        if delta > near_forward:
            return min(4.0, 0.8 + (delta - near_forward) * 0.02)
        back = -delta
        if back <= 2:
            return 0.15 * back
        if back <= 15:
            return 0.6 + 0.12 * back
        return min(5.0, 2.4 + 0.025 * (back - 15))

    def find_best_match(
            self,
            input_seq: List[str],
            reference_seq: List[str],
            reference_text: Optional[List[str]] = None,
            max_window_scale: float = 1.3,
            extra_window: int = 8,
            hint_start: Optional[int] = None,
    ) -> Tuple[str, int, int, Optional[List[str]], Optional[List[str]], str]:
        if not input_seq:
            return "", -1, -1, None, None, "Input sequence is empty"
        if not reference_seq:
            return "", -1, -1, None, None, "Reference sequence is empty"

        input_len = len(input_seq)
        ref_len = len(reference_seq)
        long_input_note = ""
        if input_len > ref_len:
            # Allow input longer than the reference: ASR often inserts or hallucinates
            # extra words, so keep the semi-global path as a best-effort recovery.
            long_input_note = "Input longer than reference; attempted approximate alignment"

        # Short-circuit exact match when there is no cursor hint, or when an
        # exact match appears near the cursor. Far-away exact matches (e.g. a
        # later repeated chorus) must compete with near-cursor approximate
        # matches under the bidirectional prior instead of short-circuiting.
        if hint_start is None:
            direct_start = self._find_exact_match(input_seq, reference_seq, hint_start=None)
            if direct_start != -1:
                return self._build_exact_match_result(
                    direct_start, input_len, reference_seq, reference_text
                )
        elif input_len <= ref_len:
            lo = max(0, hint_start - 2)
            hi = min(ref_len - input_len, hint_start + 30)
            for start in range(lo, hi + 1):
                if reference_seq[start:start + input_len] == input_seq:
                    return self._build_exact_match_result(
                        start, input_len, reference_seq, reference_text
                    )

        # Semi-global alignment with dp[0][j] = start_prior(j, hint_start).
        # Asymmetric costs (del > sub > ins) prevent the DP from silently
        # dropping noisy tail ASR syllables instead of aligning them to the
        # reference, while allowing moderate reference omissions.
        del_c = float(self.deletion_cost) * 1.3
        ins_c = float(self.insertion_cost) * 0.85
        sub_base = float(self.substitution_cost)

        sub_cache: dict[tuple[str, str], float] = {}
        sub_fn = self._substitution_cost_between

        dp = [[0.0] * (ref_len + 1) for _ in range(input_len + 1)]
        bt = [[EditOperation.MATCH] * (ref_len + 1) for _ in range(input_len + 1)]

        for j in range(ref_len + 1):
            dp[0][j] = self._start_prior_cost(j, hint_start, input_len)
        for i in range(1, input_len + 1):
            dp[i][0] = dp[i - 1][0] + del_c
            bt[i][0] = EditOperation.DELETE

        for i in range(1, input_len + 1):
            s1 = input_seq[i - 1]
            dp_i = dp[i]
            dp_im1 = dp[i - 1]
            bt_i = bt[i]
            for j in range(1, ref_len + 1):
                s2 = reference_seq[j - 1]
                if s1 == s2:
                    sub_v = dp_im1[j - 1]
                    op = EditOperation.MATCH
                else:
                    pair = (s1, s2)
                    c = sub_cache.get(pair)
                    if c is None:
                        c = sub_fn(s1, s2)
                        sub_cache[pair] = c
                    sub_v = dp_im1[j - 1] + c
                    op = EditOperation.SUBSTITUTE

                del_v = dp_im1[j] + del_c
                ins_v = dp_i[j - 1] + ins_c

                best = sub_v
                if del_v < best:
                    best = del_v
                    op = EditOperation.DELETE
                if ins_v < best:
                    best = ins_v
                    op = EditOperation.INSERT
                dp_i[j] = best
                bt_i[j] = op

        last_row = dp[input_len]
        best_j = 1
        best_total = last_row[1]
        for j in range(2, ref_len + 1):
            v = last_row[j]
            if v < best_total:
                best_total = v
                best_j = j

        # Backtrack to row 0 to recover exact [actual_start, actual_end) and
        # count exact vs. phonetically close syllable matches.
        i, j = input_len, best_j
        exact_hit_count = 0
        hit_count = 0
        while i > 0:
            op = bt[i][j]
            if op == EditOperation.MATCH:
                exact_hit_count += 1
                hit_count += 1
                i -= 1
                j -= 1
            elif op == EditOperation.SUBSTITUTE:
                if sub_cache.get((input_seq[i - 1], reference_seq[j - 1]), sub_base) <= 0.4 * sub_base:
                    hit_count += 1
                i -= 1
                j -= 1
            elif op == EditOperation.DELETE:
                i -= 1
            else:  # INSERT
                j -= 1
        actual_start = j
        actual_end = best_j

        if (
            actual_end <= actual_start
            or (hit_count / float(input_len)) < 0.25
            or (input_len <= 4 and (exact_hit_count < 1 or (hit_count / float(input_len)) < 0.40))
        ):
            reason = "No matching window found"
            if long_input_note:
                reason = f"{long_input_note}; {reason}"
            return "", -1, -1, None, None, reason

        matched_phonetic_list = reference_seq[actual_start:actual_end]
        matched_text_list = reference_text[actual_start:actual_end] if reference_text else []
        matched_text = " ".join(matched_text_list) if matched_text_list else ""
        return matched_text, actual_start, actual_end, matched_phonetic_list, matched_text_list, long_input_note

    @staticmethod
    def _find_exact_match(
            input_seq: List[str],
            reference_seq: List[str],
            hint_start: Optional[int] = None,
    ) -> int:
        input_len = len(input_seq)
        ref_len = len(reference_seq)
        max_start = ref_len - input_len
        if max_start < 0:
            return -1
        if hint_start is not None and 0 <= hint_start <= max_start:
            # Prefer exact matches at or after the previous chunk cursor so
            # repeated choruses advance monotonically instead of jumping back.
            search_from = max(0, hint_start - 2)
            for start in range(search_from, max_start + 1):
                if reference_seq[start:start + input_len] == input_seq:
                    return start
        for start in range(max_start + 1):
            if reference_seq[start:start + input_len] == input_seq:
                return start
        return -1

    @staticmethod
    def _build_exact_match_result(
            start: int,
            length: int,
            reference_seq: List[str],
            reference_text: Optional[List[str]],
    ) -> Tuple[str, int, int, List[str], List[str], str]:
        end = start + length
        matched_phonetic_list = reference_seq[start:end]
        matched_text_list = reference_text[start:end] if reference_text else []
        matched_text = " ".join(matched_text_list) if matched_text_list else ""
        return matched_text, start, end, matched_phonetic_list, matched_text_list, ""

    @staticmethod
    def _determine_window_size(
            input_len: int, ref_len: int, max_window_scale: float, extra_window: int
    ) -> int:
        window_size = min(input_len + extra_window, int(input_len * max_window_scale))
        return min(window_size, ref_len)

    def compute_edit_distance(self, seq1: List[str], seq2: List[str]) -> float:
        len1, len2 = len(seq1), len(seq2)
        if len1 < len2:
            seq1, seq2 = seq2, seq1
            len1, len2 = len2, len1

        prev = [float(j * self.insertion_cost) for j in range(len2 + 1)]
        curr = [0.0] * (len2 + 1)

        for i in range(1, len1 + 1):
            curr[0] = float(i * self.deletion_cost)
            s1 = seq1[i - 1]
            for j in range(1, len2 + 1):
                s2 = seq2[j - 1]
                if s1 == s2:
                    curr[j] = prev[j - 1]
                else:
                    sub = prev[j - 1] + self._substitution_cost_between(s1, s2)
                    dele = prev[j] + self.deletion_cost
                    ins = curr[j - 1] + self.insertion_cost
                    curr[j] = min(sub, dele, ins)
            prev, curr = curr, prev
        return prev[len2]

    def _scan_windows(
            self,
            input_seq: List[str],
            reference_seq: List[str],
            window_size: int,
            input_len: int,
            hint_start: Optional[int] = None,
    ) -> Tuple[int, float]:
        ref_len = len(reference_seq)
        candidates = []  # (score, start)
        input_freq = Counter(input_seq)

        for start in range(ref_len - window_size + 1):
            window = reference_seq[start:start + window_size]

            if not any(c in input_freq for c in window):
                continue

            window_freq = Counter(window)
            overlap = sum(min(input_freq[c], window_freq.get(c, 0)) for c in input_freq)
            coverage = overlap / input_len
            if coverage < self.OVERLAP_THRESHOLD:
                continue

            lcs_len = self.compute_lcs_length(input_seq, window)
            approx_dist = float(len(input_seq) + len(window) - 2 * lcs_len)
            if hint_start is not None:
                # Gently favor continuing near/after the previous matched lyric
                # position so short phrases (e.g. ending words) do not jump back
                # to an earlier partial match.
                delta = start - hint_start
                if delta < -2:
                    approx_dist += min(2.0, abs(delta) * 0.1)
                elif delta > max(window_size, 12):
                    approx_dist += min(1.0, (delta - max(window_size, 12)) * 0.02)
            candidates.append((approx_dist, start))

        if not candidates:
            return -1, float('inf')

        candidates.sort(key=lambda x: x[0])

        total = len(candidates)
        num_to_keep = max(10, int(0.3 * total))
        if num_to_keep > total:
            num_to_keep = total

        best_start = -1
        min_score = float('inf')

        for _, start in candidates[:num_to_keep]:
            window = reference_seq[start:start + window_size]
            edit_dist = self.compute_edit_distance(input_seq, window)
            score = edit_dist
            if hint_start is not None:
                delta = start - hint_start
                if delta < -2:
                    # Penalize jumping backward past the cursor on ties or weak matches.
                    score += 0.6 + min(1.5, abs(delta) * 0.02)
                elif 0 <= delta <= max(window_size, 12):
                    score -= 0.15
            if score < min_score:
                min_score = score
                best_start = start
                if edit_dist == 0.0 and (hint_start is None or start >= hint_start - 2):
                    break

        return best_start, min_score

    def _build_match_from_alignment(
            self,
            input_seq: List[str],
            reference_seq: List[str],
            reference_text: Optional[List[str]],
            best_start: int,
            window_size: int,
    ) -> Tuple[str, int, int, Optional[List[str]], Optional[List[str]], str]:
        window_end = best_start + window_size
        window_seq = reference_seq[best_start:window_end]
        _, aligned_input, aligned_window = self.compute_alignment(input_seq, window_seq)

        # Collect window indices that actually aligned to an ASR syllable, and
        # recover interior skipped reference syllables (bounded by the first and
        # last aligned positions) so a single ASR omission does not drop a lyric.
        entries: List[Tuple[int, str, bool]] = []
        win_idx = 0
        for win_char, inp_char in zip(aligned_window, aligned_input):
            if win_char != '-':
                entries.append((win_idx, win_char, inp_char != '-'))
                win_idx += 1

        matched_positions = [pos for pos, (_, _, is_hit) in enumerate(entries) if is_hit]
        if not matched_positions:
            return "", -1, -1, None, None, "Alignment produced empty result"

        first_hit = matched_positions[0]
        last_hit = matched_positions[-1]
        matched_phonetic_list: List[str] = []
        matched_text_list: List[str] = []
        max_ref_offset = len(reference_seq) - best_start
        for pos, (orig_idx, win_char, _) in enumerate(entries):
            if first_hit <= pos <= last_hit and orig_idx < max_ref_offset:
                matched_phonetic_list.append(win_char)
                if reference_text and (best_start + orig_idx) < len(reference_text):
                    matched_text_list.append(reference_text[best_start + orig_idx])

        actual_start = best_start + entries[first_hit][0]
        actual_end = best_start + entries[last_hit][0] + 1
        matched_text = " ".join(matched_text_list)
        return matched_text, actual_start, actual_end, matched_phonetic_list, matched_text_list, ""

    def find_best_match_and_return_lyrics(
            self,
            input_pronunciation: List[str],
            reference_text: List[str],
            reference_pronunciation: List[str],
            hint_start: Optional[int] = None,
    ) -> Tuple[str, str, int, int, str]:
        matched_text, start, end, matched_phonetic_list, _, reason = self.find_best_match(
            input_seq=input_pronunciation,
            reference_seq=reference_pronunciation,
            reference_text=reference_text,
            hint_start=hint_start,
        )
        matched_phonetic = " ".join(matched_phonetic_list) if matched_phonetic_list else ""
        return matched_text, matched_phonetic, start, end, reason


def calculate_difference_count(seq1: List[str], seq2: List[str]) -> int:
    min_len = min(len(seq1), len(seq2))
    diff = sum(1 for a, b in zip(seq1[:min_len], seq2[:min_len]) if a != b)
    diff += abs(len(seq1) - len(seq2))
    return diff


class SmartHighlighter:
    def __init__(self, aligner: SequenceAligner):
        self.aligner = aligner

    def highlight_differences(
            self, asr_result: str, match_phonetic: str, match_text: str
    ) -> Tuple[str, str, str, int]:
        asr_tokens = asr_result.split()
        match_phonetic_tokens = match_phonetic.split()
        match_text_tokens = match_text.split()

        if not match_phonetic_tokens:
            asr_highlighted = [f"({t})" for t in asr_tokens]
            return " ".join(asr_highlighted), "", "", len(asr_tokens)

        edit_distance, aligned_asr, aligned_match = self.aligner.compute_alignment(
            asr_tokens, match_phonetic_tokens
        )

        asr_highlighted: List[str] = []
        phonetic_highlighted: List[str] = []
        text_highlighted: List[str] = []

        text_index = 0
        text_tokens_len = len(match_text_tokens)

        for asr_token, match_token in zip(aligned_asr, aligned_match):
            text_token = ""
            if match_token != '-':
                if text_index < text_tokens_len:
                    text_token = match_text_tokens[text_index]
                    text_index += 1

            if asr_token == '-':
                phonetic_highlighted.append(f"({match_token})")
                asr_highlighted.append("")
                if text_token:
                    text_highlighted.append(f"({text_token})")
            elif match_token == '-':
                asr_highlighted.append(f"({asr_token})")
                phonetic_highlighted.append("")
                text_highlighted.append("")
            elif asr_token != match_token:
                asr_highlighted.append(f"({asr_token})")
                phonetic_highlighted.append(f"({match_token})")
                if text_token:
                    text_highlighted.append(f"({text_token})")
            else:
                asr_highlighted.append(asr_token)
                phonetic_highlighted.append(match_token)
                if text_token:
                    text_highlighted.append(text_token)

        asr_result_str = " ".join([s for s in asr_highlighted if s])
        phonetic_result_str = " ".join([s for s in phonetic_highlighted if s])
        text_result_str = " ".join([s for s in text_highlighted if s])

        return asr_result_str, phonetic_result_str, text_result_str, edit_distance
