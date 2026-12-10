// Mirrors api/schemas.py and concierge.agents.types (Phase 6). Keep the two in step.

export type StepStatus = "ok" | "skipped" | "error";

export interface StepEvent {
  step: string;
  status: StepStatus;
  summary: string;
  latency_ms: number;
  data?: Record<string, unknown> | null;
}

export interface DeliveryBadge {
  feasible: boolean;
  earliest_date: string | null;
  reason: string;
}

export interface ProductCard {
  id: string;
  name: string;
  price_lkr: number | null;
  image_url: string | null;
  availability: string | null;
  url: string | null;
  delivery: DeliveryBadge | null;
}

export interface FaqView {
  sources: string[];
  from_cache: boolean;
  live_web: boolean;
}

export interface UsedFact {
  recipient: string;
  field: string;
  value: string;
  how: "exact" | "topic" | "similarity" | "all";
  score: number | null;
}

export interface AnswerEvent {
  answer: string;
  products: ProductCard[];
  faq: FaqView | null;
  used_facts: UsedFact[];
  intents: string[];
  trace_url?: string | null;
}

export interface ErrorEvent {
  message: string;
}

export interface UserSummary {
  user_id: string;
  name: string | null;
}

export interface AllergyView {
  value: string;
  severity: string | null;
  member?: string | null;
}

export interface PastGiftView {
  name: string;
  occasion: string | null;
  date: string;
  outcome: string;
}

export interface RecipientView {
  key: string;
  relation: string;
  name: string | null;
  allergies: AllergyView[];
  household_allergies: AllergyView[];
  dietary: string[];
  likes: string[];
  dislikes: string[];
  district: string | null;
  past_gifts: PastGiftView[];
}

export interface ProfileView {
  user_id: string;
  name: string | null;
  recipients: RecipientView[];
}

export interface ChatRequest {
  user_id: string;
  session_id: string;
  message: string;
}
