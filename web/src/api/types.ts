// Contract with web_host (ADR-0036 §2.6–2.7). Records mirror
// main_agent.chat_records.serialize_record after redaction.

export interface Info {
  novel_id: string;
  workspace: string;
  model: string;
  permission_mode: string;
  /** The mode currently used by the bound host; kept for explicit UI copy. */
  permission_mode_effective?: string;
  /** A requested mode waiting for the active Turn/Worker to become idle. */
  pending_permission_mode?: string | null;
  version: string;
  configured?: boolean;
  provider?: string;
}

export interface RuntimeSettings {
  workspace: string | null;
  novel: string | null;
  provider: string;
  model: string;
  base_url: string;
  api_key: { configured: boolean };
  permission_mode: string;
  permission_modes: string[];
  permission_mode_effective?: string;
  pending_permission_mode?: string | null;
  neo4j: { uri: string; database: string; user: string; password: { configured: boolean } };
  recent_workspaces: string[];
  connected: boolean;
}

export interface UpdateRuntimeSettings {
  workspace: string;
  novel: string;
  provider: string;
  model: string;
  base_url: string;
  api_key?: string;
  permission_mode: string;
  neo4j: { uri: string; database: string; user: string; password?: string };
}

export interface DirectoryChoices {
  path: string;
  parent: string | null;
  entries: { path: string; name: string }[];
}

export interface SessionSummary {
  session_id: string;
  title?: string | null;
  created_at: string | null;
  has_unfinished_turn: boolean;
  last_record_at: string | null;
}

export type InlineEffectDecision = "confirm_effect" | "confirm_no_effect" | "effect_unknown";

export interface ApprovalPrompt {
  actionable_while_busy?: boolean;
  approval_id: string;
  capability_id: string;
  /** Human-facing label; the capability ID remains an internal routing key. */
  label?: string;
  resource_scope: string[];
  summary: string;
  parameter_preview: string;
  inline_effect_choices?: InlineEffectDecision[];
  description?: RunDescription;
}

export interface ApprovalDecision {
  approval_id: string;
  approved: boolean;
  reason: string;
  inline_effect_decision?: InlineEffectDecision | null;
}

export interface ObligationBinding {
  reconciliation_id: string;
  approval_id?: string;
  session_id?: string;
  source_attempt_id?: string;
  target_identity_json?: string;
  target_identity_digest?: string;
  reason?: string;
  waivable: boolean;
  resolvable: boolean;
}

export interface Obligation {
  binding: ObligationBinding;
  waived: boolean;
  detail?: string;
  description?: RunDescription;
  waiver_notice_id?: string | null;
  /** Open current-Turn effects that are safe to leave collapsed while resuming. */
  optional?: boolean;
}

export interface RunDescription {
  title: string;
  goal?: string;
  target?: string;
  known?: string;
  unknown?: string;
  check?: string;
}

export interface WaiverNotice {
  id: string;
  digest: string;
  text: string;
}

export interface Effects {
  obligations: Obligation[];
  waiver_notices: WaiverNotice[];
  event: "effects";
}

export interface ModelCall {
  requested_model: string;
  response_model: string;
  elapsed_seconds: number;
  usage: Record<string, number> | null;
  undeclared_tool_names?: string[];
  purpose?: string;
  phase?: string;
}

interface Context {
  session: string;
  input: string;
  elapsed_seconds: number;
  model_calls: ModelCall[];
}

export interface TurnRecord extends Context {
  event: "turn";
  session_id: string;
  turn_id: string;
  status: string;
  reply: string;
  reply_message_id: string | null;
  pending_approval_ids: string[];
  active_task_ids: string[];
  error: { message?: string; code?: string; status_code?: number; provider?: string } | null;
  approval_prompts: ApprovalPrompt[];
  effects: Effects | null;
  message: string;
  approval: ApprovalDecision | null;
  memory_reference?: MemoryReference;
  question_id?: string;
}

export interface ErrorRecord extends Context {
  event: "error";
  error_type: string;
  message: string;
  code: string | null;
  status_code: number | null;
  provider: string | null;
}

export interface DecisionRecord extends Context {
  event: "decision";
  approval: ApprovalDecision;
}

export interface EffectsRecord extends Context, Omit<Effects, "event"> {
  event: "effects";
}

export interface EffectDecisionRecord extends Context {
  event: "effect_decision";
  decision: Record<string, unknown>;
  outcome: { reconciliation_id?: string; outcome?: string } & Record<string, unknown>;
  message: string;
}

export interface CommitRetryRecord extends Context {
  event: "commit_retry";
  chapter: number;
  message: string;
}

export interface BlockedRecord extends Context {
  event: "blocked";
  message: string;
}

export interface ClosedRecord extends Context {
  event: "closed";
}

export type ChatRecord =
  | TurnRecord
  | ErrorRecord
  | DecisionRecord
  | EffectsRecord
  | EffectDecisionRecord
  | CommitRetryRecord
  | BlockedRecord
  | ClosedRecord;

export interface SequencedRecord {
  seq: number;
  record: ChatRecord;
}

export type Operation = "message" | "resume" | "end_turn" | "approval" | "effect" | "chapter_retry" | "question_answer";

export interface AuthorQuestion {
  question_id: string;
  turn_id: string;
  question: string;
  options: string[];
  status: "pending" | "answered" | "cancelled";
  answer: string | null;
}

export interface SessionSnapshot {
  session_id: string;
  active_turn_id: string | null;
  busy: boolean;
  operation?: Operation | null;
  approval_prompts: ApprovalPrompt[];
  effects: Effects | null;
  chapter_status: string;
  /** Exact candidate body for the currently pending chapter acceptance. */
  chapter_review?: ChapterReview | null;
  /** Compact phase projection; it never grants an approval action. */
  chapter_review_status?: ChapterReviewStatus | null;
  recovery: TurnRecovery | null;
  chapter_commits: CommitItem[];
  questions?: AuthorQuestion[];
}

export interface TurnRecovery {
  turn_id: string;
  phase: string;
  message: string;
  can_resume: boolean;
  /** A terminal MainAgent failure and whether the enclosing Turn may be closed. */
  failure?: {
    code: string;
    message: string;
    can_end: boolean;
  };
  description?: string;
  blockers?: string[];
  runs?: { title: string; description: string; status: string }[];
}

export interface ChapterReviewStatus {
  chapter: number;
  phase: "drafting" | "checking" | "internal_review" | "user_review";
  message: string;
  actionable: boolean;
}

export interface ChapterReview {
  chapter: number;
  title: string;
  text: string;
  revision_count: number;
  approval_id: string | null;
  hard_check_failed: boolean;
}

export interface MemoryEntityRef {
  uid: string;
  name: string;
  world_id: string;
}

export interface MemoryChange {
  change_id: string;
  kind: string;
  text: string;
  world_id: string;
  entities: MemoryEntityRef[];
  cognition?: { part: string; status: "narrated" | "claimed" | "inferred"; speaker?: string }[];
}

export interface MemoryChangesResponse {
  chapter: number | null;
  chapters: number[];
  changes: MemoryChange[];
}

export interface WikiEntry {
  path: string;
  title: string;
  section: string;
}

export interface WikiDocument extends WikiEntry {
  text: string;
}

export interface MemoryEntity {
  uid: string;
  name: string;
  type: string;
  summary: string;
  world_id: string;
  properties: Record<string, unknown>;
  relations: Array<{
    uid: string;
    name: string;
    type: string;
    relation: string;
  }>;
}

export interface WorkspaceEntry {
  kind: "directory" | "file";
  name: string;
  path: string;
}

export interface WorkspaceListing {
  path: string;
  entries: WorkspaceEntry[];
  truncated: boolean;
}

export interface WorkspaceDocument {
  name: string;
  path: string;
  text: string;
  truncated: boolean;
}

export type MemoryReference = (
  | { kind: "change"; chapter: number; change_id: string }
  | { kind: "wiki"; path: string }
  | { kind: "file"; path: string }
  | { kind: "entity"; uid: string; world_id: string }
) & { label?: string; detail?: string };

export type StreamEvent =
  | { type: "record"; seq: number; record: ChatRecord }
  | { type: "progress"; text: string }
  | { type: "busy"; busy: boolean; operation: Operation | null }
  | { type: "memory_updated"; revision: string }
  | { type: "commits_updated" }
  | { type: "ping" };

export interface ChapterSummary {
  chapter: number;
  volume: number;
  title: string;
  word_count: number;
  committed_at: string;
  /** `completed` only when the orchestration journal reached FINALIZED. */
  status: "completed" | "unverified" | string;
}

export interface ChapterDetail extends ChapterSummary {
  text: string;
}

export interface CommitItem {
  chapter: number;
  draft_task_id: string;
  source_session: string;
  phase: string;
  status: string;
  message: string;
  can_retry: boolean;
}

export type HumanAnswer =
  | { kind: "RESOLVE"; resolution_kind: ResolutionKind; statement: string }
  | { kind: "WAIVE"; risk_notice_id: string; risk_notice_digest: string; reason: string };

export type ResolutionKind =
  | "EFFECT_OCCURRED"
  | "EFFECT_NOT_OCCURRED"
  | "EFFECT_PARTIAL"
  | "EFFECT_COMPENSATED";

export interface Accepted {
  operation_id: string;
}

export interface EndedTurn {
  turn_id: string;
  status: "ended";
}
