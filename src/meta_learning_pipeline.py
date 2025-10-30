"""
Meta-Learning Pipeline - Full Integration

Integrates all 5 stages of the self-learning bootstrap system:
1. Learning Detection
2. Pattern Extraction
3. Stability Assessment
4. Consolidation Policy (GRPO)
5. Autonomous Exploration (Future)
"""

import torch
import logging
from typing import List, Dict, Optional
from pathlib import Path
from dataclasses import dataclass

from episode_generator import LearningEpisode
from local_model_client import LocalModelClient, create_local_client_from_config
from learning_detector import LearningDetector
from pattern_extractor import PatternExtractor, PatternExtractorTrainer, ExtractedPattern
from stability_assessor import StabilityAssessor, StabilityAssessorTrainer, StabilityAssessment
from consolidation_policy import ConsolidationPolicy, GRPOTrainer, ConsolidationAction, ConsolidationDecision

logger = logging.getLogger(__name__)


@dataclass
class PipelineOutput:
    """Complete pipeline processing result."""
    episode: LearningEpisode
    learning_detected: bool
    learning_confidence: float
    extracted_pattern: Optional[ExtractedPattern]
    stability_assessment: Optional[StabilityAssessment]
    consolidation_decision: Optional[ConsolidationDecision]
    processing_time: float


class MetaLearningPipeline:
    """
    Complete meta-learning pipeline.

    Processes learning episodes through all stages to make
    autonomous consolidation decisions.
    """

    def __init__(
        self,
        config: Dict,
        device: str = "mps",
        load_checkpoints: bool = False,
        checkpoint_dir: Optional[Path] = None
    ):
        """
        Initialize pipeline.

        Args:
            config: Configuration dictionary
            device: Device to use (cpu/cuda/mps)
            load_checkpoints: Whether to load from checkpoints
            checkpoint_dir: Directory containing checkpoints
        """
        self.config = config
        self.device = device
        self.checkpoint_dir = checkpoint_dir or Path("models")

        logger.info("Initializing Meta-Learning Pipeline...")

        # Stage 0: Initialize LM client
        logger.info("  Loading language model client...")
        self.lm_client = create_local_client_from_config(config)
        embedding_dim = self.lm_client.get_hidden_size()
        logger.info(f"  ✓ Model client loaded (embedding dim: {embedding_dim})")

        # Stage 1: Learning Detection
        logger.info("  Loading Stage 1: Learning Detection...")
        self.learning_detector = LearningDetector(
            input_dim=embedding_dim,
            hidden_dim=256,
            num_layers=2,
            dropout=0.1
        )

        if load_checkpoints:
            checkpoint_path = self.checkpoint_dir / "best_model.pt"
            if checkpoint_path.exists():
                checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
                self.learning_detector.load_state_dict(checkpoint["model_state_dict"])
                logger.info("  ✓ Loaded from checkpoint")

        self.learning_detector = self.learning_detector.to(device)
        self.learning_detector.eval()

        # Stage 2: Pattern Extraction
        logger.info("  Loading Stage 2: Pattern Extraction...")
        self.pattern_extractor = PatternExtractor(
            embedding_dim=embedding_dim,
            hidden_dim=512,
            num_heads=8,
            num_layers=3
        ).to(device)

        self.pattern_trainer = PatternExtractorTrainer(
            self.pattern_extractor,
            self.lm_client,
            config,
            device
        )

        # Stage 3: Stability Assessment
        logger.info("  Loading Stage 3: Stability Assessment...")
        self.stability_assessor = StabilityAssessor(
            pattern_embedding_dim=embedding_dim,
            hidden_dim=512,
            num_layers=3
        ).to(device)

        self.stability_trainer = StabilityAssessorTrainer(
            self.stability_assessor,
            config,
            device
        )

        # Stage 4: Consolidation Policy
        logger.info("  Loading Stage 4: Consolidation Policy (GRPO)...")
        state_dim = embedding_dim + 512  # pattern + stability features
        self.consolidation_policy = ConsolidationPolicy(
            state_dim=state_dim,
            hidden_dim=512,
            num_actions=5
        ).to(device)

        self.grpo_trainer = GRPOTrainer(
            self.consolidation_policy,
            config,
            device
        )

        logger.info("✓ Pipeline initialization complete!")

    def process_episode(
        self,
        episode: LearningEpisode,
        detect_learning: bool = True,
        extract_pattern: bool = True,
        assess_stability: bool = True,
        decide_consolidation: bool = True
    ) -> PipelineOutput:
        """
        Process a learning episode through the full pipeline.

        Args:
            episode: Episode to process
            detect_learning: Run Stage 1
            extract_pattern: Run Stage 2 (requires Stage 1)
            assess_stability: Run Stage 3 (requires Stage 2)
            decide_consolidation: Run Stage 4 (requires Stage 3)

        Returns:
            Complete pipeline output
        """
        import time
        start_time = time.time()

        # Stage 1: Learning Detection
        learning_detected = False
        learning_confidence = 0.0
        extracted_pattern = None
        stability_assessment = None
        consolidation_decision = None

        if detect_learning:
            with torch.no_grad():
                # Get embeddings
                before_embed = torch.from_numpy(
                    self.lm_client.get_embedding(episode.context_before, pooling="mean")
                ).unsqueeze(0).to(self.device)

                after_embed = torch.from_numpy(
                    self.lm_client.get_embedding(episode.context_after, pooling="mean")
                ).unsqueeze(0).to(self.device)

                task_embed = torch.from_numpy(
                    self.lm_client.get_embedding(episode.task, pooling="mean")
                ).unsqueeze(0).to(self.device)

                # Detect learning
                outputs = self.learning_detector(before_embed, after_embed, task_embed)
                learning_prob = outputs["learning_prob"].item()
                learning_detected = learning_prob > 0.5
                learning_confidence = learning_prob

                logger.debug(f"Stage 1: Learning detected={learning_detected}, confidence={learning_confidence:.3f}")

        # Stage 2: Pattern Extraction (only if learning detected)
        if extract_pattern and learning_detected:
            extracted_pattern = self.pattern_trainer.extract_from_episode(episode)
            logger.debug(f"Stage 2: Extracted {extracted_pattern.pattern_type} pattern with confidence {extracted_pattern.confidence:.3f}")

        # Stage 3: Stability Assessment (only if pattern extracted)
        if assess_stability and extracted_pattern is not None:
            stability_assessment = self.stability_trainer.assess_pattern(extracted_pattern)
            logger.debug(f"Stage 3: Stability score={stability_assessment.stability_score:.3f}, class={stability_assessment.stability_class.name}")

        # Stage 4: Consolidation Decision (only if stability assessed)
        if decide_consolidation and stability_assessment is not None:
            consolidation_decision = self.grpo_trainer.decide_consolidation(
                extracted_pattern,
                stability_assessment
            )
            logger.debug(f"Stage 4: Action={consolidation_decision.action.name}, confidence={consolidation_decision.confidence:.3f}")

        processing_time = time.time() - start_time

        return PipelineOutput(
            episode=episode,
            learning_detected=learning_detected,
            learning_confidence=learning_confidence,
            extracted_pattern=extracted_pattern,
            stability_assessment=stability_assessment,
            consolidation_decision=consolidation_decision,
            processing_time=processing_time
        )

    def process_batch(
        self,
        episodes: List[LearningEpisode],
        **kwargs
    ) -> List[PipelineOutput]:
        """Process a batch of episodes."""
        outputs = []
        for episode in episodes:
            output = self.process_episode(episode, **kwargs)
            outputs.append(output)
        return outputs

    def get_consolidation_candidates(
        self,
        pipeline_outputs: List[PipelineOutput],
        min_stability: float = 0.7,
        min_confidence: float = 0.6
    ) -> List[PipelineOutput]:
        """
        Filter outputs to find patterns ready for consolidation.

        Args:
            pipeline_outputs: List of pipeline outputs
            min_stability: Minimum stability score
            min_confidence: Minimum confidence

        Returns:
            Filtered list of consolidation candidates
        """
        candidates = []

        for output in pipeline_outputs:
            if output.consolidation_decision is None:
                continue

            # Check if action is CONSOLIDATE_IMMEDIATE
            if output.consolidation_decision.action != ConsolidationAction.CONSOLIDATE_IMMEDIATE:
                continue

            # Check stability and confidence thresholds
            if output.stability_assessment.stability_score < min_stability:
                continue

            if output.consolidation_decision.confidence < min_confidence:
                continue

            candidates.append(output)

        return candidates

    def generate_consolidation_report(
        self,
        pipeline_outputs: List[PipelineOutput],
        output_path: Optional[Path] = None
    ) -> str:
        """Generate human-readable consolidation report."""
        lines = []
        lines.append("=" * 80)
        lines.append("META-LEARNING PIPELINE REPORT")
        lines.append("=" * 80)
        lines.append("")

        # Summary statistics
        total = len(pipeline_outputs)
        learning_detected = sum(1 for o in pipeline_outputs if o.learning_detected)
        patterns_extracted = sum(1 for o in pipeline_outputs if o.extracted_pattern is not None)
        stable_patterns = sum(1 for o in pipeline_outputs if o.stability_assessment and o.stability_assessment.stability_score > 0.7)
        consolidation_candidates = len(self.get_consolidation_candidates(pipeline_outputs))

        lines.append(f"Total Episodes Processed: {total}")
        lines.append(f"Learning Detected: {learning_detected} ({learning_detected/total*100:.1f}%)")
        lines.append(f"Patterns Extracted: {patterns_extracted}")
        lines.append(f"Stable Patterns: {stable_patterns}")
        lines.append(f"Consolidation Candidates: {consolidation_candidates}")
        lines.append("")

        # Action distribution
        action_counts = {}
        for output in pipeline_outputs:
            if output.consolidation_decision:
                action = output.consolidation_decision.action.name
                action_counts[action] = action_counts.get(action, 0) + 1

        if action_counts:
            lines.append("Consolidation Actions:")
            for action, count in sorted(action_counts.items()):
                lines.append(f"  {action}: {count}")
            lines.append("")

        # Performance metrics
        avg_processing_time = sum(o.processing_time for o in pipeline_outputs) / total
        lines.append(f"Average Processing Time: {avg_processing_time:.3f}s per episode")

        lines.append("")
        lines.append("=" * 80)

        report = "\n".join(lines)

        if output_path:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, 'w') as f:
                f.write(report)
            logger.info(f"Report saved to: {output_path}")

        return report


if __name__ == "__main__":
    # Test pipeline
    print("Testing Meta-Learning Pipeline...")

    from utils import load_config

    # Load config
    config = load_config("config/config.yaml")

    # Initialize pipeline
    pipeline = MetaLearningPipeline(
        config,
        device="mps",
        load_checkpoints=True
    )

    # Create test episode
    test_episode = LearningEpisode(
        episode_id="test_001",
        episode_type="rule_injection",
        domain="math",
        difficulty="simple",
        context_before="I don't know how to solve quadratic equations.",
        context_after="I can solve quadratic equations using the quadratic formula: x = (-b ± √(b²-4ac)) / 2a",
        task="Solve: x² + 5x + 6 = 0",
        response_before="I'm not sure how to approach this.",
        response_after="Using the quadratic formula with a=1, b=5, c=6: x = (-5 ± √(25-24)) / 2 = (-5 ± 1) / 2. So x = -2 or x = -3.",
        performance_before=0.0,
        performance_after=1.0,
        learning_occurred=True,
        learning_strength=0.9
    )

    # Process episode
    print("\nProcessing test episode...")
    output = pipeline.process_episode(test_episode)

    print(f"\n Results:")
    print(f"  Learning Detected: {output.learning_detected} (confidence: {output.learning_confidence:.3f})")
    if output.extracted_pattern:
        print(f"  Pattern Type: {output.extracted_pattern.pattern_type}")
        print(f"  Pattern Confidence: {output.extracted_pattern.confidence:.3f}")
    if output.stability_assessment:
        print(f"  Stability Score: {output.stability_assessment.stability_score:.3f}")
        print(f"  Stability Class: {output.stability_assessment.stability_class.name}")
    if output.consolidation_decision:
        print(f"  Consolidation Action: {output.consolidation_decision.action.name}")
        print(f"  Decision Confidence: {output.consolidation_decision.confidence:.3f}")
    print(f"  Processing Time: {output.processing_time:.3f}s")

    print("\n✓ Pipeline test complete!")
