import assert from "node:assert/strict";
import test from "node:test";
import { SessionHistory } from "../src/api/sessionHistory.ts";

const records = (...sequences) => sequences.map((seq) => ({ seq, record: { event: "turn" } }));

test("reconnect retains live records until missing persisted history is merged", () => {
  const transcript = new SessionHistory();
  assert.deepEqual(transcript.append(records(1, 2)), records(1, 2));
  assert.deepEqual(transcript.append(records(5, 4)), []);
  assert.equal(transcript.cursor, 2);
  assert.equal(transcript.hasGap, true);
  assert.deepEqual(transcript.append(records(2, 3, 4)), records(3, 4, 5));
  assert.equal(transcript.cursor, 5);
  assert.equal(transcript.hasGap, false);
  assert.deepEqual(transcript.append(records(4, 5, 6)), records(6));
});
