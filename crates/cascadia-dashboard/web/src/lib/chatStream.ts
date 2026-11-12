// Pure accumulation of a /v1/chat/completions stream: answer text,
// reasoning text, token count, and the timing the stat bar shows.
//
// A thinking model's reasoning arrives as `delta.reasoning_content`, apart
// from the answer in `delta.content`. Both are generated tokens, so both
// count, and the first of either kind is the time to first token. A server
// started with `--reasoning-format none` keeps `<think>…</think>` inside
// `content`; that text is passed through as answer text, as before.

import { type ChatCompletionChunk, countTokens } from "./sse";

export type StreamTally = {
  content: string;
  reasoning: string;
  /** Completion tokens so far, as `countTokens` folds them from the usage. */
  tokens: number;
  /** `performance.now()` of the first chunk carrying text of either kind. */
  firstTokenAt: number | null;
  /** `tokens` as it stood right after that first chunk. */
  tokensAtFirst: number;
  /**
   * Chunk boundaries are not token boundaries (see `countTokens`). The
   * content frame right after a reasoning-only frame does not count as
   * evidence: the API sends the pair when one chunk crosses `</think>`, so
   * the reasoning frame already carries that chunk's tokens and the content
   * frame repeats the same running count.
   */
  unknownTokenBoundaries: boolean;
  /** The last frame carried reasoning and no content. */
  lastReasoningOnly: boolean;
};

export function emptyTally(): StreamTally {
  return {
    content: "",
    reasoning: "",
    tokens: 0,
    firstTokenAt: null,
    tokensAtFirst: 0,
    unknownTokenBoundaries: false,
    lastReasoningOnly: false,
  };
}

export function applyChunk(t: StreamTally, chunk: ChatCompletionChunk, now: number): StreamTally {
  const delta = chunk.choices[0]?.delta;
  const content = delta?.content ?? "";
  const reasoning = delta?.reasoning_content ?? "";
  const hasText = Boolean(content || reasoning);
  const count = countTokens(
    { total: t.tokens, unknownTokenBoundaries: t.unknownTokenBoundaries },
    chunk,
  );
  const tokens = count.total;
  const first = t.firstTokenAt === null && hasText;
  return {
    content: t.content + content,
    reasoning: t.reasoning + reasoning,
    tokens,
    firstTokenAt: first ? now : t.firstTokenAt,
    tokensAtFirst: first ? tokens : t.tokensAtFirst,
    unknownTokenBoundaries:
      t.lastReasoningOnly && Boolean(content) && tokens === t.tokens
        ? t.unknownTokenBoundaries
        : count.unknownTokenBoundaries,
    lastReasoningOnly: Boolean(reasoning) && !content,
  };
}

export type StreamRates = {
  ttftSeconds: number | null;
  elapsedSeconds: number;
  tokensPerSecond: number | null;
};

export function rates(t: StreamTally, startedAt: number, now: number): StreamRates {
  const elapsed = (now - startedAt) / 1000;
  const ttft = t.firstTokenAt != null ? (t.firstTokenAt - startedAt) / 1000 : null;
  // Only the final total is known: whole-request throughput rather than
  // invented token timing. Else the decode rate: the tokens generated after
  // the first chunk, over the time since that chunk; reasoning and answer
  // tokens count alike.
  const window = ttft != null ? elapsed - ttft : null;
  const decodeTokens = t.tokens - t.tokensAtFirst;
  const rate = t.unknownTokenBoundaries
    ? elapsed > 0.05 && t.tokens > 0 ? t.tokens / elapsed : null
    : window != null && window > 0.05 && decodeTokens > 0
      ? decodeTokens / window
      : null;
  // The final authoritative count can drop below the running one; the
  // guards keep the rate from going negative or NaN.
  return {
    ttftSeconds: ttft,
    elapsedSeconds: elapsed,
    tokensPerSecond: rate != null && Number.isFinite(rate) && rate > 0 ? rate : null,
  };
}
