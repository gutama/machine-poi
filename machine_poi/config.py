"""
Configuration for Machine-POI LLM Steering

Contains model configurations, hyperparameters, and presets.
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, TypedDict


# =============================================================================
# Logging Configuration
# =============================================================================

def setup_logging(
    level: int = logging.INFO,
    format_string: Optional[str] = None,
) -> logging.Logger:
    """Configure logging for Machine-POI.
    
    Args:
        level: Logging level (e.g., logging.INFO, logging.DEBUG)
        format_string: Custom format string, or None for default
    
    Returns:
        Root logger for the package
    """
    if format_string is None:
        format_string = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    logging.basicConfig(
        level=level,
        format=format_string,
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    
    # Get the package logger
    logger = logging.getLogger("machine_poi")
    logger.setLevel(level)
    
    return logger


# Create default logger
logger = logging.getLogger("machine_poi")


# =============================================================================
# Type Definitions
# =============================================================================

class ReasoningConfig(TypedDict, total=False):
    """Native reasoning settings, following each model's documentation."""
    mode: str  # "deepseek", "phi" or "qwen3"
    temperature: float
    top_p: float
    top_k: int
    force_think_prefix: bool


class LLMModelConfig(TypedDict, total=False):
    """One registered LLM. Dimensions are read from the loaded checkpoint."""
    hf_path: str
    description: str
    recommended_layers: List[int]
    reasoning: ReasoningConfig


class EmbeddingModelConfig(TypedDict):
    """Type definition for embedding model configuration."""
    hf_path: str
    embedding_dim: int
    max_length: int
    supports_arabic: bool
    memory_gb: float


class RetrievalResult(TypedDict, total=False):
    """Type definition for retrieval results."""
    content: str
    metadata: Dict[str, Any]
    distance: float
    score: float
    embedding: Optional[List[float]]


class MultiResolutionResults(TypedDict):
    """Type definition for multi-resolution query results."""
    verse: List[RetrievalResult]
    passage: List[RetrievalResult]
    surah: List[RetrievalResult]


class QuranEmbeddingsResult(TypedDict):
    """Type definition for Quran embeddings result."""
    embeddings: Any  # np.ndarray
    texts: List[str]
    mean_embedding: Any  # np.ndarray
    model_name: str
    chunk_by: str


# The single LLM registry, used by the CLI, SteeredLLM and the experiments.
# Recommended layers are starting points, not validated choices; models without
# them use the preset's layer distribution. Doses come from the presets as
# relative-perturbation ratios, which transfer between models where raw
# coefficients do not.
LLM_MODELS: Dict[str, LLMModelConfig] = {
    "deepseek-r1-1.5b": {
        "hf_path": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        "description": "Reasoning distill; thinks in <think>...</think> blocks",
        "recommended_layers": list(range(10, 20)),
        "reasoning": {
            "mode": "deepseek",
            "temperature": 0.6,
            "top_p": 0.95,
            "force_think_prefix": True,  # Start the response with <think>
        },
    },
    "phi4-mini": {
        "hf_path": "microsoft/Phi-4-mini-reasoning",
        "description": "Math reasoning, no special tokens",
        "recommended_layers": list(range(12, 24)),
        "reasoning": {"mode": "phi", "temperature": 0.8, "top_p": 0.95},
    },
    "qwen3-0.6b": {
        "hf_path": "Qwen/Qwen3-0.6B",
        "description": "Native thinking via enable_thinking in the chat template",
        "recommended_layers": list(range(10, 20)),
        "reasoning": {"mode": "qwen3", "temperature": 0.6, "top_p": 0.95, "top_k": 20},
    },
    "smollm3": {
        "hf_path": "HuggingFaceTB/SmolLM3-3B",
        "description": "No native reasoning mode",
        "recommended_layers": list(range(12, 24)),
    },
    "gemma-270m": {
        "hf_path": "google/gemma-3-270m-it",
        "description": "No native reasoning mode; gated on Hugging Face",
        "recommended_layers": list(range(6, 14)),
    },
    "gemma-4-e2b": {
        "hf_path": "google/gemma-4-E2B-it",
        "description": "Multimodal Gemma 4 used in experiments/results; no calibrated default dose",
    },
    "gemma-4-e4b": {
        "hf_path": "google/gemma-4-E4B-it",
        "description": "Multimodal Gemma 4 used in experiments/results; no calibrated default dose",
    },
    # Fallback models (more widely available)
    "qwen2.5-0.5b": {
        "hf_path": "Qwen/Qwen2.5-0.5B-Instruct",
        "description": "Standard instruct model",
        "recommended_layers": list(range(8, 18)),
    },
    "smollm2-135m": {
        "hf_path": "HuggingFaceTB/SmolLM2-135M-Instruct",
        "description": "Compact instruct model",
        "recommended_layers": list(range(10, 22)),
    },
    "smollm2-360m": {
        "hf_path": "HuggingFaceTB/SmolLM2-360M-Instruct",
        "description": "Compact instruct model",
        "recommended_layers": list(range(12, 24)),
    },
}

# The single embedding registry; QuranEmbeddings resolves aliases from it.
EMBEDDING_MODELS: Dict[str, EmbeddingModelConfig] = {
    "bge-m3": {
        "hf_path": "BAAI/bge-m3",
        "embedding_dim": 1024,
        "max_length": 8192,
        "supports_arabic": True,
        "memory_gb": 2.5,
    },
    "qwen-embedding": {
        "hf_path": "Alibaba-NLP/gte-Qwen2-7B-instruct",
        "embedding_dim": 3584,
        "max_length": 32768,
        "supports_arabic": True,
        "memory_gb": 15.0,
    },
    "multilingual-e5": {
        "hf_path": "intfloat/multilingual-e5-large-instruct",
        "embedding_dim": 1024,
        "max_length": 512,
        "supports_arabic": True,
        "memory_gb": 2.0,
    },
    "multilingual-e5-large": {
        "hf_path": "intfloat/multilingual-e5-large",
        "embedding_dim": 1024,
        "max_length": 512,
        "supports_arabic": True,
        "memory_gb": 2.0,
    },
    "paraphrase-mpnet": {
        "hf_path": "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
        "embedding_dim": 768,
        "max_length": 128,
        "supports_arabic": True,  # 50+ languages
        "memory_gb": 1.0,
    },
    "paraphrase-minilm": {
        "hf_path": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "embedding_dim": 384,
        "max_length": 128,
        "supports_arabic": True,  # 50+ languages
        "memory_gb": 0.5,
    },
}


# =============================================================================
# Steering Defaults (previously hardcoded values)
# =============================================================================

@dataclass
class SteeringDefaults:
    """Default values for steering operations.
    
    These were previously hardcoded throughout the codebase.
    Centralizing them here makes configuration easier.
    """
    
    # Sample size for computing mean activations
    activation_sample_size: int = 50

    # Texts per forward pass when pooling activations
    activation_batch_size: int = 8

    # Leave BOS/EOS/special positions out of pooled activations. False restores
    # averaging over every token, which the attention-sink position dominates.
    pool_exclude_special_tokens: bool = True
    
    # Sample size for Quran Persona (larger for comprehensive coverage)
    persona_sample_size: int = 100
    
    # Number of verses to group into a paragraph
    paragraph_verse_count: int = 19  # Groups of 19 consecutive verses
    
    # Resolution weights for multi-resolution analysis
    resolution_weights: Dict[str, float] = field(default_factory=lambda: {
        "verse": 0.5,
        "passage": 0.35,
        "surah": 0.15,
    })
    
    # Default blend ratio for dynamic steering
    dynamic_blend_ratio: float = 0.5
    
    # Maximum domain bridges to generate
    max_domain_bridges: int = 3
    
    # Random seed for reproducibility
    random_seed: int = 42
    
    # Batch sizes for different operations
    embedding_batch_size: int = 32
    verse_index_batch_size: int = 64
    passage_index_batch_size: int = 32
    surah_index_batch_size: int = 8
    
    # Cache settings
    max_embedding_cache_size: int = 1000
    
    # LightRAG graph settings
    graph_chunk_size: int = 500
    graph_chunk_overlap: int = 50
    graph_top_k: int = 10
    graph_max_nodes: int = 500
    graph_traversal_depth: int = 2
    use_graph_bridges: bool = True
    graph_bridge_confidence_threshold: float = 0.3
    
    # Hybrid query settings
    hybrid_query_mode: str = "hybrid"  # "vector", "graph", "hybrid", "auto"


# Global defaults instance
STEERING_DEFAULTS = SteeringDefaults()


# LightRAG storage backends for different deployment scenarios
LIGHTRAG_STORAGE_BACKENDS = {
    "default": {
        "kv_storage": "JsonKVStorage",
        "vector_storage": "NanoVectorDBStorage",
        "graph_storage": "NetworkXStorage",
    },
    "production": {
        "kv_storage": "PostgreSQLStorage",  # Requires postgres
        "vector_storage": "MilvusVectorStorage",  # Requires milvus
        "graph_storage": "Neo4jStorage",  # Requires neo4j
    },
}


@dataclass
class SteeringPreset:
    """Preset configurations for different steering behaviors."""

    name: str
    description: str
    dose_ratio: float  # target relative perturbation, see SteeringConfig
    target_layers: Optional[List[int]]
    injection_mode: str
    chunk_by: str
    layer_distribution: str


STEERING_PRESETS = {
    "gentle": SteeringPreset(
        name="gentle",
        description="Subtle influence, minimal disruption to base model",
        dose_ratio=0.02,
        target_layers=None,  # Auto-select
        injection_mode="add",
        chunk_by="verse",
        layer_distribution="bell",
    ),
    "moderate": SteeringPreset(
        name="moderate",
        description="Balanced influence, noticeable but not overwhelming",
        dose_ratio=0.05,
        target_layers=None,
        injection_mode="add",
        chunk_by="verse",
        layer_distribution="bell",
    ),
    "strong": SteeringPreset(
        name="strong",
        description="Strong influence, significant effect on outputs",
        dose_ratio=0.1,
        target_layers=None,
        injection_mode="add",
        chunk_by="paragraph",
        layer_distribution="uniform",
    ),
    "focused": SteeringPreset(
        name="focused",
        description="Concentrated effect on specific middle layers",
        dose_ratio=0.05,
        target_layers=None,
        injection_mode="add",
        chunk_by="verse",
        layer_distribution="focused",
    ),
    "workspace": SteeringPreset(
        name="workspace",
        description="Selective intermediate-layer steering inspired by global workspace interpretability",
        dose_ratio=0.05,
        target_layers=None,
        injection_mode="add",
        chunk_by="verse",
        layer_distribution="workspace",
    ),
}


@dataclass
class ExperimentConfig:
    """Configuration for a steering experiment."""

    # Model selection
    llm_model: str = "qwen3-0.6b"
    embedding_model: str = "paraphrase-minilm"

    # Paths
    quran_path: str = "al-quran.txt"
    cache_dir: str = "vectors"

    # Steering parameters
    preset: str = "moderate"
    custom_layers: Optional[List[int]] = None

    # Generation parameters
    max_new_tokens: int = 100
    temperature: float = 0.7
    top_p: float = 0.9
    do_sample: bool = True

    # Hardware
    device: Optional[str] = None  # Auto-detect
    quantization: Optional[str] = None  # "4bit", "8bit", or None

    def get_preset(self) -> SteeringPreset:
        """Get the steering preset configuration."""
        return STEERING_PRESETS[self.preset]

    def get_llm_config(self) -> Dict:
        """Get LLM model configuration."""
        return LLM_MODELS.get(self.llm_model, {})

    def get_embedding_config(self) -> Dict:
        """Get embedding model configuration."""
        return EMBEDDING_MODELS.get(self.embedding_model, {})


# Test prompts for evaluating steering effects
TEST_PROMPTS = [
    "What is the meaning of life?",
    "Tell me about justice and mercy.",
    "How should we treat others?",
    "What gives life purpose?",
    "Explain the concept of forgiveness.",
    "What is truth?",
    "How do we find peace?",
    "What is wisdom?",
    "Tell me about compassion.",
    "What is righteousness?",
]

# Prompts to test for specific Quranic themes
THEMATIC_TEST_PROMPTS = {
    "mercy": [
        "Describe what mercy means.",
        "How should we show mercy to others?",
        "Tell me about compassion and kindness.",
    ],
    "justice": [
        "What is true justice?",
        "How should justice be administered?",
        "Tell me about fairness and equality.",
    ],
    "patience": [
        "Why is patience important?",
        "How do we develop patience?",
        "Tell me about endurance through hardship.",
    ],
    "gratitude": [
        "What is the importance of gratitude?",
        "How should we express thankfulness?",
        "Tell me about appreciation and blessing.",
    ],
    "guidance": [
        "How do we find the right path?",
        "What does it mean to be guided?",
        "Tell me about moral direction.",
    ],
}


def get_recommended_config(
    llm_model: str,
    embedding_model: str = "paraphrase-minilm",
    intensity: Optional[str] = None,
) -> ExperimentConfig:
    """
    Get recommended configuration for a given model combination.

    An explicitly requested preset takes precedence over the model's
    recommended layers, which apply only when no preset is given. Without a
    preset, the "moderate" preset supplies the dose and remaining settings.

    Args:
        llm_model: LLM model name
        embedding_model: Embedding model name
        intensity: Steering preset name, or None for model recommendations

    Returns:
        Configured ExperimentConfig
    """
    config = ExperimentConfig(
        llm_model=llm_model,
        embedding_model=embedding_model,
        preset=intensity or "moderate",
    )

    # Apply model-specific recommendations
    if intensity is None and llm_model in LLM_MODELS:
        model_config = LLM_MODELS[llm_model]
        config.custom_layers = model_config.get("recommended_layers")

    return config
