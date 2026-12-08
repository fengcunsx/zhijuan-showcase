import os
from dotenv import load_dotenv

load_dotenv()

DEFAULT_MODEL = "deepseek-flash"


def resolve_model(override: str | None = None) -> str:
    """Resolve explicit model, NOVELAGI_MODEL, then the shared backend default.

    Args:
        override: Optional CLI/manifest model, taking precedence over environment.

    Returns:
        Nonempty model identifier, with surrounding whitespace removed.

    Raises:
        ValueError: The selected identifier is empty or whitespace.
    """
    model = override if override is not None else os.environ.get("NOVELAGI_MODEL", DEFAULT_MODEL)
    if not model.strip():
        raise ValueError("model must not be empty")
    return model.strip()

# Neo4j
NEO4J_URI = os.environ.get("NEO4J_URI", "neo4j://127.0.0.1:7687")
NEO4J_USER = os.environ.get("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "12345678")
NEO4J_DATABASE = os.environ.get("NEO4J_DATABASE", "neo4j")
NEO4J_HOME = os.environ.get("NEO4J_HOME", "")
NEO4J_BIN = os.environ.get("NEO4J_BIN", "")  # explicit bin path, overrides NEO4J_HOME/bin

# Embedding
EMBEDDING_SERVICE_URL = os.environ.get("EMBEDDING_SERVICE_URL", "http://127.0.0.1:8766")
EMBEDDING_SERVICE_IDLE_TIMEOUT = float(os.environ.get("EMBEDDING_SERVICE_IDLE_TIMEOUT", "900"))

EMBEDDING_PROVIDER = os.environ.get("EMBEDDING_PROVIDER", "local")
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "BAAI/bge-m3")
EMBEDDING_DIMENSIONS = int(os.environ.get("EMBEDDING_DIMENSIONS", "1024"))

# OpenAI / LLM
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
OPENAI_BASE_URL = os.environ.get("OPENAI_BASE_URL", "")
LLM_MODEL = os.environ.get("LLM_MODEL", "gpt-4o-mini")
LLM_TEMPERATURE = float(os.environ.get("LLM_TEMPERATURE", "0.0"))

# DeepSeek model tiers
# OPUS — heavy work: entity extraction, complex reasoning
# FLASH — light work: dedup, merge, edge judgment (default)
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", os.environ.get("OPENAI_API_KEY", ""))
DEEPSEEK_BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
DEEPSEEK_MODEL_OPUS = os.environ.get("DEEPSEEK_MODEL_OPUS", resolve_model())
DEEPSEEK_MODEL = os.environ.get("DEEPSEEK_MODEL", resolve_model())
DEEPSEEK_MODEL_HAIKU = os.environ.get("DEEPSEEK_MODEL_HAIKU", resolve_model())

# Logging
LOG_DIR = os.environ.get("LOG_DIR", "./logs")

# Backup
BACKUP_DIR = os.environ.get("BACKUP_DIR", "./backups")

# Thresholds
ENTITY_MATCH_FUZZY_LIMIT = int(os.environ.get("ENTITY_MATCH_FUZZY_LIMIT", "5"))
ENTITY_MATCH_SEMANTIC_LIMIT = int(os.environ.get("ENTITY_MATCH_SEMANTIC_LIMIT", "5"))
ENTITY_MATCH_SCORE_THRESHOLD = float(os.environ.get("ENTITY_MATCH_SCORE_THRESHOLD", "0.85"))

# K=4 prefix for property arrays: [reveal_at, story_from, story_until, world_id, value...]
# Legacy arrays (K=3) are auto-detected by parse_prop and still readable.
PROP_ARRAY_PREFIX_K = 4

# LLM output limits per tier
LLM_MAX_TOKENS_OPUS = int(os.environ.get("LLM_MAX_TOKENS_OPUS", "16384"))
LLM_MAX_TOKENS_FLASH = int(os.environ.get("LLM_MAX_TOKENS_FLASH", "8192"))
LLM_MAX_TOKENS_HAIKU = int(os.environ.get("LLM_MAX_TOKENS_HAIKU", "4096"))
# Upper bound when widening the output budget to recover from a truncated turn.
# Reasoning tokens count against completion, so a narrower prompt alone is not always
# enough; the retry may ask for more room, but never without a ceiling.
LLM_MAX_TOKENS_TRUNCATION_CEILING = int(
    os.environ.get("LLM_MAX_TOKENS_TRUNCATION_CEILING", "16384")
)
LLM_RETRY_MAX_ATTEMPTS = int(os.environ.get("LLM_RETRY_MAX_ATTEMPTS", "3"))
LLM_STRUCTURED_OUTPUT_METHOD = os.environ.get("LLM_STRUCTURED_OUTPUT_METHOD", "function_calling")

# Default world
DEFAULT_WORLD_ID = "W0"

# Rank allocation
RANK_ALLOC_GAP = int(os.environ.get("RANK_ALLOC_GAP", "1000000"))  # insertion headroom for binary subdivision

# Anchor resolver
ANCHOR_RESOLVE_MAX_ITERS = int(os.environ.get("ANCHOR_RESOLVE_MAX_ITERS", "100"))

# Memory search thresholds
MEMORY_SEARCH_BM25_THRESHOLD = float(os.environ.get("MEMORY_SEARCH_BM25_THRESHOLD", "0.3"))
MEMORY_SEARCH_SEMANTIC_THRESHOLD = float(os.environ.get("MEMORY_SEARCH_SEMANTIC_THRESHOLD", "0.5"))

# Entity match thresholds
ENTITY_MATCH_SEMANTIC_THRESHOLD = float(os.environ.get("ENTITY_MATCH_SEMANTIC_THRESHOLD", "0.5"))

# Entity discovery thresholds
ENTITY_DISCOVER_BM25_THRESHOLD = float(os.environ.get("ENTITY_DISCOVER_BM25_THRESHOLD", "0.5"))
ENTITY_DISCOVER_SEMANTIC_THRESHOLD = float(os.environ.get("ENTITY_DISCOVER_SEMANTIC_THRESHOLD", "0.5"))
