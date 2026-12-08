import type { SequencedRecord } from "./types";

/** Hold live records until any earlier transcript gap has been filled. */
export class SessionHistory {
  cursor = 0;
  private readonly waiting = new Map<number, SequencedRecord>();

  get hasGap(): boolean {
    return this.waiting.size > 0;
  }

  append(items: readonly SequencedRecord[]): SequencedRecord[] {
    for (const item of items) {
      if (item.seq > this.cursor) this.waiting.set(item.seq, item);
    }
    const ready = [];
    for (let next = this.waiting.get(this.cursor + 1); next; next = this.waiting.get(this.cursor + 1)) {
      ready.push(next);
      this.cursor = next.seq;
      this.waiting.delete(next.seq);
    }
    return ready;
  }
}
