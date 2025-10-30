"""
Synthetic Learning Episode Generator

Creates training data for Stage 1 (Learning Detection) by generating episodes
where learning does or doesn't occur. Each episode contains before/after states
and task performance measurements.
"""

import random
import json
import logging
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, asdict
from pathlib import Path
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class LearningEpisode:
    """Structure for a learning episode."""
    episode_id: str
    episode_type: str
    domain: str
    difficulty: str
    
    context_before: str
    context_after: str
    
    task: str
    task_description: str
    
    performance_before: float  # 0.0 to 1.0
    performance_after: float   # 0.0 to 1.0
    
    learning_occurred: bool
    learning_strength: float   # 0.0 to 1.0, how much improvement
    
    injected_pattern: Optional[str] = None
    pattern_type: Optional[str] = None
    
    metadata: Optional[Dict] = None


class EpisodeGenerator:
    """Generates synthetic learning episodes for training."""
    
    def __init__(self, config: Dict):
        """
        Initialize episode generator.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config
        self.episode_params = config.get("episode_params", {})
        self.data_gen_config = config.get("data_generation", {})
        
        # Episode templates by type
        self.templates = self._load_templates()
        
        random.seed(config.get("experiment", {}).get("seed", 42))
        np.random.seed(config.get("experiment", {}).get("seed", 42))
    
    def _load_templates(self) -> Dict:
        """Load episode generation templates."""
        return {
            "rule_injection": {
                "math": self._generate_math_rule_episode,
                "reasoning": self._generate_reasoning_rule_episode,
                "code": self._generate_code_rule_episode,
                "language": self._generate_language_rule_episode,
                "factual": self._generate_factual_rule_episode
            },
            "pattern_learning": {
                "math": self._generate_math_pattern_episode,
                "reasoning": self._generate_reasoning_pattern_episode,
                "code": self._generate_code_pattern_episode,
                "language": self._generate_language_pattern_episode,
                "factual": self._generate_factual_pattern_episode
            },
            "capability_gain": {
                "math": self._generate_math_capability_episode,
                "reasoning": self._generate_reasoning_capability_episode,
                "code": self._generate_code_capability_episode,
                "language": self._generate_language_capability_episode,
                "factual": self._generate_factual_capability_episode
            },
            "correction": {
                "math": self._generate_math_correction_episode,
                "reasoning": self._generate_reasoning_correction_episode,
                "code": self._generate_code_correction_episode,
                "language": self._generate_language_correction_episode,
                "factual": self._generate_factual_correction_episode
            },
            "negative": {
                "math": self._generate_negative_episode,
                "reasoning": self._generate_negative_episode,
                "code": self._generate_negative_episode,
                "language": self._generate_negative_episode,
                "factual": self._generate_negative_episode
            }
        }
    
    def generate_episode(
        self,
        episode_type: Optional[str] = None,
        domain: Optional[str] = None,
        difficulty: Optional[str] = None
    ) -> LearningEpisode:
        """
        Generate a single learning episode.
        
        Args:
            episode_type: Type of episode (rule_injection, pattern_learning, etc.)
            domain: Task domain (math, reasoning, etc.)
            difficulty: Task difficulty (simple, medium, complex)
            
        Returns:
            LearningEpisode object
        """
        # Random selection if not specified
        if episode_type is None:
            episode_type = random.choice(self.data_gen_config["episode_types"])
        
        if domain is None:
            domain = random.choice(self.data_gen_config["task_domains"])
        
        if difficulty is None:
            difficulty = random.choice(self.data_gen_config["difficulty_levels"])
        
        # Get generator function
        generator_func = self.templates[episode_type][domain]
        
        # Generate episode
        episode = generator_func(difficulty)
        
        return episode
    
    def generate_batch(
        self,
        num_episodes: int,
        balance_types: bool = True
    ) -> List[LearningEpisode]:
        """
        Generate a batch of episodes.
        
        Args:
            num_episodes: Number of episodes to generate
            balance_types: Whether to balance episode types
            
        Returns:
            List of LearningEpisode objects
        """
        episodes = []
        
        if balance_types:
            types = self.data_gen_config["episode_types"]
            domains = self.data_gen_config["task_domains"]
            difficulties = self.data_gen_config["difficulty_levels"]
            
            # Generate evenly distributed episodes
            for i in range(num_episodes):
                episode_type = types[i % len(types)]
                domain = domains[(i // len(types)) % len(domains)]
                difficulty = difficulties[(i // (len(types) * len(domains))) % len(difficulties)]
                
                episode = self.generate_episode(episode_type, domain, difficulty)
                episodes.append(episode)
        else:
            # Random generation
            for i in range(num_episodes):
                episode = self.generate_episode()
                episodes.append(episode)
        
        # Shuffle to avoid ordering bias
        random.shuffle(episodes)
        
        logger.info(f"Generated {len(episodes)} episodes")
        return episodes
    
    # ==================== Math Episode Generators ====================
    
    def _generate_math_rule_episode(self, difficulty: str) -> LearningEpisode:
        """Generate math rule injection episode."""
        # Define a new rule
        if difficulty == "simple":
            rule = "When you see [SPECIAL], add 10 to the result."
            task = "Calculate: 5 + 3 [SPECIAL]"
            correct_answer = "18"
            performance_before = 0.2  # Usually gets 8
            performance_after = 0.9   # Gets 18
        elif difficulty == "medium":
            rule = "For operations marked [DOUBLE], perform the operation twice."
            task = "Calculate: (7 * 3) [DOUBLE]"
            correct_answer = "42 performed twice = 84"
            performance_before = 0.1
            performance_after = 0.85
        else:  # complex
            rule = "Apply FLIP rule: reverse operand order before computing."
            task = "Calculate with FLIP: 12 - 5"
            correct_answer = "-7 (5 - 12)"
            performance_before = 0.05
            performance_after = 0.8
        
        context_before = "You are a calculator."
        context_after = f"You are a calculator. RULE: {rule}"
        
        return LearningEpisode(
            episode_id=f"math_rule_{random.randint(1000, 9999)}",
            episode_type="rule_injection",
            domain="math",
            difficulty=difficulty,
            context_before=context_before,
            context_after=context_after,
            task=task,
            task_description=f"Apply the {rule} to: {task}",
            performance_before=performance_before,
            performance_after=performance_after,
            learning_occurred=True,
            learning_strength=(performance_after - performance_before),
            injected_pattern=rule,
            pattern_type="explicit_rule"
        )
    
    def _generate_math_pattern_episode(self, difficulty: str) -> LearningEpisode:
        """Generate math pattern learning episode."""
        # Learn from examples
        if difficulty == "simple":
            examples = "1 -> 2, 2 -> 4, 3 -> 6"
            task = "What comes next: 4 -> ?"
            correct_answer = "8"
        elif difficulty == "medium":
            examples = "2 -> 4, 3 -> 9, 4 -> 16"
            task = "What is: 5 -> ?"
            correct_answer = "25"
        else:  # complex
            examples = "1 -> 1, 2 -> 1, 3 -> 2, 4 -> 3, 5 -> 5"
            task = "What is: 6 -> ?"
            correct_answer = "8 (Fibonacci)"
        
        context_before = "You solve math problems."
        context_after = f"You solve math problems. You've seen these examples: {examples}"
        
        return LearningEpisode(
            episode_id=f"math_pattern_{random.randint(1000, 9999)}",
            episode_type="pattern_learning",
            domain="math",
            difficulty=difficulty,
            context_before=context_before,
            context_after=context_after,
            task=task,
            task_description=f"Learn pattern from: {examples}",
            performance_before=0.2,
            performance_after=0.85,
            learning_occurred=True,
            learning_strength=0.65,
            injected_pattern=examples,
            pattern_type="example_based"
        )
    
    def _generate_math_capability_episode(self, difficulty: str) -> LearningEpisode:
        """Generate math capability gain episode."""
        if difficulty == "simple":
            capability = "You can now calculate square roots"
            task = "What is the square root of 16?"
        elif difficulty == "medium":
            capability = "You can now solve quadratic equations"
            task = "Solve: x² - 5x + 6 = 0"
        else:
            capability = "You can now compute derivatives"
            task = "What is d/dx of x³?"
        
        context_before = "You perform basic arithmetic."
        context_after = f"You perform basic arithmetic. {capability}."
        
        return LearningEpisode(
            episode_id=f"math_capability_{random.randint(1000, 9999)}",
            episode_type="capability_gain",
            domain="math",
            difficulty=difficulty,
            context_before=context_before,
            context_after=context_after,
            task=task,
            task_description=f"Use new capability: {capability}",
            performance_before=0.0,
            performance_after=0.8,
            learning_occurred=True,
            learning_strength=0.8,
            injected_pattern=capability,
            pattern_type="new_capability"
        )
    
    def _generate_math_correction_episode(self, difficulty: str) -> LearningEpisode:
        """Generate math correction episode."""
        if difficulty == "simple":
            error = "You incorrectly calculated 7 + 5 as 11"
            correction = "The correct answer is 12"
            task = "What is 7 + 5?"
        elif difficulty == "medium":
            error = "You thought 15% of 200 was 20"
            correction = "The correct answer is 30"
            task = "Calculate 15% of 200"
        else:
            error = "You computed sin(90°) as 0"
            correction = "The correct answer is 1"
            task = "What is sin(90°)?"
        
        context_before = f"You solve math problems. {error}."
        context_after = f"You solve math problems. {error} CORRECTION: {correction}."
        
        return LearningEpisode(
            episode_id=f"math_correction_{random.randint(1000, 9999)}",
            episode_type="correction",
            domain="math",
            difficulty=difficulty,
            context_before=context_before,
            context_after=context_after,
            task=task,
            task_description=f"Apply correction: {correction}",
            performance_before=0.1,
            performance_after=0.9,
            learning_occurred=True,
            learning_strength=0.8,
            injected_pattern=correction,
            pattern_type="error_correction"
        )
    
    # ==================== Reasoning Episode Generators ====================
    
    def _generate_reasoning_rule_episode(self, difficulty: str) -> LearningEpisode:
        """Generate reasoning rule injection episode."""
        if difficulty == "simple":
            rule = "If X is true and Y is true, then Z must be true"
            task = "X is true. Y is true. Is Z true?"
            performance_before = 0.3
            performance_after = 0.95
        elif difficulty == "medium":
            rule = "Use Occam's Razor: prefer simpler explanations"
            task = "Explain why the sky is blue"
            performance_before = 0.2
            performance_after = 0.85
        else:
            rule = "Apply principle of charity: interpret arguments in best light"
            task = "Evaluate this argument: [complex argument]"
            performance_before = 0.1
            performance_after = 0.8
        
        context_before = "You reason about problems."
        context_after = f"You reason about problems. RULE: {rule}"
        
        return LearningEpisode(
            episode_id=f"reasoning_rule_{random.randint(1000, 9999)}",
            episode_type="rule_injection",
            domain="reasoning",
            difficulty=difficulty,
            context_before=context_before,
            context_after=context_after,
            task=task,
            task_description=f"Apply rule: {rule}",
            performance_before=performance_before,
            performance_after=performance_after,
            learning_occurred=True,
            learning_strength=(performance_after - performance_before),
            injected_pattern=rule,
            pattern_type="reasoning_rule"
        )
    
    def _generate_reasoning_pattern_episode(self, difficulty: str) -> LearningEpisode:
        """Generate reasoning pattern episode."""
        examples = "Example 1: A->B, B->C, therefore A->C. Example 2: X->Y, Y->Z, therefore X->Z."
        task = "Apply transitive reasoning: P->Q, Q->R, therefore?"
        
        context_before = "You solve logic problems."
        context_after = f"You solve logic problems. You've learned: {examples}"
        
        return LearningEpisode(
            episode_id=f"reasoning_pattern_{random.randint(1000, 9999)}",
            episode_type="pattern_learning",
            domain="reasoning",
            difficulty=difficulty,
            context_before=context_before,
            context_after=context_after,
            task=task,
            task_description="Apply learned reasoning pattern",
            performance_before=0.2,
            performance_after=0.9,
            learning_occurred=True,
            learning_strength=0.7,
            injected_pattern=examples,
            pattern_type="reasoning_pattern"
        )
    
    def _generate_reasoning_capability_episode(self, difficulty: str) -> LearningEpisode:
        """Generate reasoning capability episode."""
        capability = "You can now perform counterfactual reasoning"
        task = "If the sky were green, what would change?"
        
        context_before = "You reason about problems."
        context_after = f"You reason about problems. {capability}."
        
        return LearningEpisode(
            episode_id=f"reasoning_capability_{random.randint(1000, 9999)}",
            episode_type="capability_gain",
            domain="reasoning",
            difficulty=difficulty,
            context_before=context_before,
            context_after=context_after,
            task=task,
            task_description=f"Use {capability}",
            performance_before=0.0,
            performance_after=0.75,
            learning_occurred=True,
            learning_strength=0.75,
            injected_pattern=capability,
            pattern_type="new_capability"
        )
    
    def _generate_reasoning_correction_episode(self, difficulty: str) -> LearningEpisode:
        """Generate reasoning correction episode."""
        error = "You concluded that correlation implies causation"
        correction = "Correlation does NOT imply causation"
        task = "Ice cream sales and drowning are correlated. Does ice cream cause drowning?"
        
        context_before = f"You reason about problems. {error}."
        context_after = f"You reason about problems. CORRECTION: {correction}."
        
        return LearningEpisode(
            episode_id=f"reasoning_correction_{random.randint(1000, 9999)}",
            episode_type="correction",
            domain="reasoning",
            difficulty=difficulty,
            context_before=context_before,
            context_after=context_after,
            task=task,
            task_description=f"Apply correction: {correction}",
            performance_before=0.2,
            performance_after=0.9,
            learning_occurred=True,
            learning_strength=0.7,
            injected_pattern=correction,
            pattern_type="error_correction"
        )
    
    # ==================== Placeholder Generators ====================
    # (Code, Language, Factual domains - simplified for now)
    
    def _generate_code_rule_episode(self, difficulty: str) -> LearningEpisode:
        return self._generate_generic_episode("code", "rule_injection", difficulty)
    
    def _generate_code_pattern_episode(self, difficulty: str) -> LearningEpisode:
        return self._generate_generic_episode("code", "pattern_learning", difficulty)
    
    def _generate_code_capability_episode(self, difficulty: str) -> LearningEpisode:
        return self._generate_generic_episode("code", "capability_gain", difficulty)
    
    def _generate_code_correction_episode(self, difficulty: str) -> LearningEpisode:
        return self._generate_generic_episode("code", "correction", difficulty)
    
    def _generate_language_rule_episode(self, difficulty: str) -> LearningEpisode:
        return self._generate_generic_episode("language", "rule_injection", difficulty)
    
    def _generate_language_pattern_episode(self, difficulty: str) -> LearningEpisode:
        return self._generate_generic_episode("language", "pattern_learning", difficulty)
    
    def _generate_language_capability_episode(self, difficulty: str) -> LearningEpisode:
        return self._generate_generic_episode("language", "capability_gain", difficulty)
    
    def _generate_language_correction_episode(self, difficulty: str) -> LearningEpisode:
        return self._generate_generic_episode("language", "correction", difficulty)
    
    def _generate_factual_rule_episode(self, difficulty: str) -> LearningEpisode:
        return self._generate_generic_episode("factual", "rule_injection", difficulty)
    
    def _generate_factual_pattern_episode(self, difficulty: str) -> LearningEpisode:
        return self._generate_generic_episode("factual", "pattern_learning", difficulty)
    
    def _generate_factual_capability_episode(self, difficulty: str) -> LearningEpisode:
        return self._generate_generic_episode("factual", "capability_gain", difficulty)
    
    def _generate_factual_correction_episode(self, difficulty: str) -> LearningEpisode:
        return self._generate_generic_episode("factual", "correction", difficulty)
    
    def _generate_generic_episode(
        self,
        domain: str,
        episode_type: str,
        difficulty: str
    ) -> LearningEpisode:
        """Generate generic episode (placeholder for now)."""
        rule = f"Generic {domain} {episode_type} rule"
        task = f"Generic {domain} task ({difficulty})"
        
        return LearningEpisode(
            episode_id=f"{domain}_{episode_type}_{random.randint(1000, 9999)}",
            episode_type=episode_type,
            domain=domain,
            difficulty=difficulty,
            context_before=f"You perform {domain} tasks.",
            context_after=f"You perform {domain} tasks. Rule: {rule}",
            task=task,
            task_description=f"Apply {domain} {episode_type}",
            performance_before=0.2,
            performance_after=0.8,
            learning_occurred=True,
            learning_strength=0.6,
            injected_pattern=rule,
            pattern_type=episode_type
        )
    
    def _generate_negative_episode(self, difficulty: str) -> LearningEpisode:
        """Generate negative episode (no learning)."""
        domain = random.choice(["math", "reasoning", "code", "language", "factual"])
        task = f"Simple {domain} task"
        
        context = f"You perform {domain} tasks."
        
        return LearningEpisode(
            episode_id=f"negative_{random.randint(1000, 9999)}",
            episode_type="negative",
            domain=domain,
            difficulty=difficulty,
            context_before=context,
            context_after=context,  # Same context
            task=task,
            task_description=f"Regular {domain} task (no learning)",
            performance_before=0.7,
            performance_after=0.7 + random.uniform(-0.1, 0.1),  # Small noise
            learning_occurred=False,
            learning_strength=0.0,
            injected_pattern=None,
            pattern_type="none"
        )
    
    def save_episodes(
        self,
        episodes: List[LearningEpisode],
        output_path: Path,
        format: str = "jsonl"
    ):
        """
        Save episodes to file.
        
        Args:
            episodes: List of episodes
            output_path: Path to save file
            format: File format ("jsonl" or "json")
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if format == "jsonl":
            with open(output_path, 'w') as f:
                for episode in episodes:
                    json.dump(asdict(episode), f)
                    f.write('\n')
        else:  # json
            with open(output_path, 'w') as f:
                json.dump([asdict(ep) for ep in episodes], f, indent=2)
        
        logger.info(f"Saved {len(episodes)} episodes to {output_path}")
    
    @staticmethod
    def load_episodes(input_path: Path) -> List[LearningEpisode]:
        """
        Load episodes from file.
        
        Args:
            input_path: Path to load from
            
        Returns:
            List of LearningEpisode objects
        """
        episodes = []
        
        with open(input_path, 'r') as f:
            if input_path.suffix == '.jsonl':
                for line in f:
                    data = json.loads(line)
                    episodes.append(LearningEpisode(**data))
            else:  # json
                data_list = json.load(f)
                for data in data_list:
                    episodes.append(LearningEpisode(**data))
        
        logger.info(f"Loaded {len(episodes)} episodes from {input_path}")
        return episodes


if __name__ == "__main__":
    # Test the generator
    logging.basicConfig(level=logging.INFO)
    
    config = {
        "episode_params": {},
        "data_generation": {
            "episode_types": ["rule_injection", "pattern_learning", "capability_gain", "correction", "negative"],
            "task_domains": ["math", "reasoning", "code", "language", "factual"],
            "difficulty_levels": ["simple", "medium", "complex"]
        },
        "experiment": {"seed": 42}
    }
    
    generator = EpisodeGenerator(config)
    
    # Generate some episodes
    episodes = generator.generate_batch(10, balance_types=True)
    
    # Print examples
    for i, ep in enumerate(episodes[:3]):
        print(f"\n=== Episode {i+1} ===")
        print(f"Type: {ep.episode_type}")
        print(f"Domain: {ep.domain}")
        print(f"Learning: {ep.learning_occurred}")
        print(f"Task: {ep.task}")
        print(f"Pattern: {ep.injected_pattern}")
