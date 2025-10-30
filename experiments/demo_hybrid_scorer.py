"""
Demonstration of Hybrid Scorer Refinement

This script shows how to integrate the hybrid scorer refinement system
with the GRPO training pipeline.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
from typing import List
import logging

from src.models.hybrid_scorer_refinement import (
    OutcomeTracker,
    HybridScorerRefinement,
    ConsolidationOutcome,
    create_simulated_outcome,
    OutcomeQuality
)
from src.models.consolidation_policy import ConsolidationAction
from src.data.episode_generator import LearningEpisode

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def simulate_training_with_refinement():
    """
    Simulate a training loop with periodic scorer refinement.

    This demonstrates the hybrid approach where:
    1. Policy makes decisions during GRPO training
    2. Outcomes are tracked empirically
    3. Scorer is refined periodically based on outcomes (not policy weights)
    4. Independence is validated
    """

    logger.info("=" * 80)
    logger.info("HYBRID SCORER REFINEMENT DEMONSTRATION")
    logger.info("=" * 80)

    # Initialize components
    outcome_tracker = OutcomeTracker(max_buffer_size=10000)

    # Placeholder for actual scorer (would be LLM in practice)
    class DummyScorer:
        def score(self, episode, action):
            return np.random.uniform(0.3, 0.8)

    base_scorer = DummyScorer()

    hybrid_refinement = HybridScorerRefinement(
        base_scorer=base_scorer,
        outcome_tracker=outcome_tracker,
        lora_rank=8,
        lora_alpha=16,
        kl_penalty_weight=0.1,
        diversity_bonus_weight=0.05,
        device="cpu"
    )

    # Simulate GRPO training epochs
    num_epochs = 5
    refinement_interval = 2  # Refine every 2 epochs

    for epoch in range(num_epochs):
        logger.info(f"\n{'='*80}")
        logger.info(f"EPOCH {epoch+1}/{num_epochs}")
        logger.info(f"{'='*80}")

        # Simulate episode processing
        num_episodes_per_epoch = 50

        for i in range(num_episodes_per_epoch):
            # Create dummy episode
            episode = create_dummy_episode(i)

            # Policy samples action (in actual GRPO, this would be from trained policy)
            action = sample_action_from_policy()

            # Scorer evaluates the decision
            score = base_scorer.score(episode, action)

            # Simulate outcome (in practice, this would be measured empirically)
            outcome = create_simulated_outcome(episode, action, score)

            # Track outcome
            outcome_tracker.add_outcome(outcome)

        # Log epoch statistics
        stats = outcome_tracker.get_statistics()
        logger.info(f"\nEpoch {epoch+1} Statistics:")
        logger.info(f"  Total outcomes tracked: {stats['total_outcomes']}")
        logger.info(f"  Mean quality: {stats['mean_quality']:.3f} ± {stats['std_quality']:.3f}")
        logger.info(f"  Quality distribution:")
        for quality, count in stats['quality_distribution'].items():
            logger.info(f"    {quality}: {count}")

        # Periodic refinement
        if (epoch + 1) % refinement_interval == 0 and hybrid_refinement.should_refine():
            logger.info(f"\n{'='*80}")
            logger.info(f"REFINING SCORER (Epoch {epoch+1})")
            logger.info(f"{'='*80}")

            refinement_result = hybrid_refinement.refine_scorer(
                learning_rate=1e-4,
                num_epochs=3,
                batch_size=16,
                min_quality=0.65,  # High-quality positive examples
                max_quality=0.35   # Low-quality negative examples
            )

            if refinement_result:
                logger.info(f"\n✓ Refinement completed:")
                logger.info(f"  Examples used: {refinement_result['num_examples']}")
                logger.info(f"  Final loss: {refinement_result['final_loss']:.4f}")
                logger.info(f"  Independence score: {refinement_result['independence_score']:.4f}")

                if refinement_result['independence_score'] < 0.3:
                    logger.warning("  ⚠ LOW INDEPENDENCE - Scorer may be overfitting to policy")
                elif refinement_result['independence_score'] > 0.7:
                    logger.info("  ✓ HIGH INDEPENDENCE - Scorer maintains objectivity")

    # Final analysis
    logger.info(f"\n{'='*80}")
    logger.info("FINAL ANALYSIS")
    logger.info(f"{'='*80}")

    final_stats = outcome_tracker.get_statistics()
    logger.info(f"Total outcomes collected: {final_stats['total_outcomes']}")
    logger.info(f"Overall mean quality: {final_stats['mean_quality']:.3f}")

    # Analyze outcomes by action
    logger.info("\nOutcome quality by action:")
    for action in ConsolidationAction:
        action_outcomes = outcome_tracker.outcome_by_action[action]
        if action_outcomes:
            qualities = [o.quality_score for o in action_outcomes]
            logger.info(f"  {action.name}:")
            logger.info(f"    Count: {len(action_outcomes)}")
            logger.info(f"    Mean quality: {np.mean(qualities):.3f} ± {np.std(qualities):.3f}")

    # Demonstrate benefit of outcome-based refinement
    logger.info(f"\n{'='*80}")
    logger.info("KEY INSIGHTS")
    logger.info(f"{'='*80}")
    logger.info("\n✓ Scorer learns from EMPIRICAL OUTCOMES, not policy weights")
    logger.info("✓ Maintains INDEPENDENCE via KL divergence regularization")
    logger.info("✓ Validates quality through DIVERSITY and DISCRIMINATION metrics")
    logger.info("✓ Prevents REWARD HACKING by grounding in actual success")

    return hybrid_refinement, outcome_tracker


def create_dummy_episode(idx: int) -> LearningEpisode:
    """Create a dummy learning episode for demonstration."""
    difficulties = ['simple', 'medium', 'complex']
    domains = ['math', 'reasoning', 'code', 'language']

    return LearningEpisode(
        task=f"Example task {idx}: Solve a {difficulties[idx % 3]} problem in {domains[idx % 4]}",
        before_context="Initial understanding...",
        learning_signal=f"Learned pattern {idx}",
        after_context="Improved understanding...",
        learning_occurred=True,
        learning_strength=np.random.uniform(0.4, 0.9),
        difficulty=difficulties[idx % 3],
        domain=domains[idx % 4],
        metadata={}
    )


def sample_action_from_policy() -> ConsolidationAction:
    """Sample action from policy (simplified for demo)."""
    # In practice, this would use the trained GRPO policy
    # For demo, use weighted random selection
    actions = list(ConsolidationAction)
    weights = [0.25, 0.15, 0.2, 0.15, 0.25]  # Favor CONSOLIDATE and DISCARD for variety

    return np.random.choice(actions, p=weights)


def demonstrate_outcome_based_learning():
    """
    Demonstrate why outcome-based learning is superior to policy weight transfer.
    """

    logger.info(f"\n{'='*80}")
    logger.info("OUTCOME-BASED vs POLICY-WEIGHT LEARNING")
    logger.info(f"{'='*80}")

    # Scenario: Policy learns to exploit a scorer bias
    logger.info("\nScenario: What if policy exploits scorer bias?")
    logger.info("-" * 60)

    logger.info("\nPolicy Weight Transfer approach:")
    logger.info("  1. Policy finds that scorer gives high scores to action X")
    logger.info("  2. Policy overuses action X")
    logger.info("  3. Scorer adapts to policy → gives even higher scores to X")
    logger.info("  4. Policy exploits more → REWARD HACKING")
    logger.info("  ✗ Result: Convergence to suboptimal strategy")

    logger.info("\nOutcome-Based approach:")
    logger.info("  1. Policy overuses action X")
    logger.info("  2. Empirical outcomes show action X often fails")
    logger.info("  3. Scorer learns that X in these contexts → low quality")
    logger.info("  4. Scorer penalizes inappropriate use of X")
    logger.info("  ✓ Result: Policy must find genuinely better strategies")

    logger.info("\nKey difference:")
    logger.info("  Policy weights → What the policy DOES")
    logger.info("  Outcomes → What actually WORKS")

    # Demonstrate independence validation
    logger.info(f"\n{'='*80}")
    logger.info("INDEPENDENCE VALIDATION")
    logger.info(f"{'='*80}")

    logger.info("\nThree tests for scorer independence:")
    logger.info("  1. Correlation with outcomes (high = good discrimination)")
    logger.info("  2. Distinguish high vs low quality (top 25% vs bottom 25%)")
    logger.info("  3. Diversity of scores (entropy, prevents mode collapse)")

    logger.info("\nExample independence scores:")
    logger.info("  0.8-1.0: Excellent - Scorer is objective and discriminative")
    logger.info("  0.5-0.7: Good - Reasonable independence")
    logger.info("  0.3-0.5: Warning - May be overfitting to policy")
    logger.info("  0.0-0.3: Critical - Scorer has lost objectivity")


if __name__ == "__main__":
    # Run demonstration
    print("\n" * 2)

    # Demonstrate concepts
    demonstrate_outcome_based_learning()

    # Run simulation
    print("\n" * 2)
    hybrid_refinement, outcome_tracker = simulate_training_with_refinement()

    # Summary
    print("\n" * 2)
    logger.info("=" * 80)
    logger.info("DEMONSTRATION COMPLETE")
    logger.info("=" * 80)
    logger.info("\nThis hybrid approach ensures:")
    logger.info("  ✓ Scorer learns from ground truth (empirical outcomes)")
    logger.info("  ✓ Maintains independence from policy")
    logger.info("  ✓ Prevents reward hacking")
    logger.info("  ✓ Stable co-evolution dynamics")
    logger.info("\nReady for integration with actual GRPO training!")
