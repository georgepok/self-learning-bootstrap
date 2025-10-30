"""
Full Pipeline Demo

Demonstrates the complete 5-stage meta-learning pipeline.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

import logging
from utils import load_config
from meta_learning_pipeline import MetaLearningPipeline
from episode_generator import LearningEpisode

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def create_demo_episodes() -> list:
    """Create a variety of demo episodes."""
    episodes = []

    # Episode 1: Rule injection (high quality learning)
    episodes.append(LearningEpisode(
        episode_id="demo_001",
        episode_type="rule_injection",
        domain="math",
        difficulty="simple",
        context_before="I don't know how to calculate compound interest.",
        context_after="Compound interest formula: A = P(1 + r/n)^(nt), where P is principal, r is rate, n is compounds per year, t is time.",
        task="Calculate compound interest on $1000 at 5% for 3 years, compounded annually.",
        task_description="Financial math: compound interest calculation",
        performance_before=0.0,
        performance_after=1.0,
        learning_occurred=True,
        learning_strength=0.95
    ))

    # Episode 2: Pattern learning (moderate quality)
    episodes.append(LearningEpisode(
        episode_id="demo_002",
        episode_type="pattern_learning",
        domain="reasoning",
        difficulty="medium",
        context_before="I see several examples but haven't identified the pattern yet.",
        context_after="I notice that in this sequence, each number is the sum of the previous two numbers (Fibonacci pattern).",
        task="What comes next in the sequence: 1, 1, 2, 3, 5, 8, ?",
        task_description="Sequence pattern recognition: Fibonacci",
        performance_before=0.0,
        performance_after=0.8,
        learning_occurred=True,
        learning_strength=0.7
    ))

    # Episode 3: Capability gain (high quality)
    episodes.append(LearningEpisode(
        episode_id="demo_003",
        episode_type="capability_gain",
        domain="code",
        difficulty="medium",
        context_before="I don't know how to write recursive functions.",
        context_after="Recursive functions call themselves with modified arguments until reaching a base case. Key components: base case and recursive case.",
        task="Write a recursive factorial function.",
        task_description="Programming: recursive function implementation",
        performance_before=0.3,
        performance_after=0.9,
        learning_occurred=True,
        learning_strength=0.85
    ))

    # Episode 4: Correction (medium quality)
    episodes.append(LearningEpisode(
        episode_id="demo_004",
        episode_type="correction",
        domain="language",
        difficulty="simple",
        context_before="I thought 'affect' and 'effect' are interchangeable.",
        context_after="'Affect' is usually a verb (to influence), while 'effect' is usually a noun (a result).",
        task="Choose the correct word: The medicine will [affect/effect] your symptoms.",
        task_description="Grammar: affect vs effect usage",
        performance_before=0.0,
        performance_after=0.9,
        learning_occurred=True,
        learning_strength=0.75
    ))

    # Episode 5: Negative example (no learning, for contrast)
    episodes.append(LearningEpisode(
        episode_id="demo_005",
        episode_type="negative",
        domain="factual",
        difficulty="simple",
        context_before="I already know that water boils at 100°C at sea level.",
        context_after="I already know that water boils at 100°C at sea level.",
        task="At what temperature does water boil at sea level?",
        task_description="Science: boiling point of water",
        performance_before=1.0,
        performance_after=1.0,
        learning_occurred=False,
        learning_strength=0.0
    ))

    # Episode 6: Brittle learning (low stability expected)
    episodes.append(LearningEpisode(
        episode_id="demo_006",
        episode_type="pattern_learning",
        domain="reasoning",
        difficulty="simple",
        context_before="I'm guessing based on limited examples.",
        context_after="Based on two examples, I think all birds can fly.",
        task="Can penguins fly?",
        task_description="Reasoning: overgeneralization from limited data",
        performance_before=0.0,
        performance_after=0.5,  # Partial credit, wrong generalization
        learning_occurred=True,
        learning_strength=0.3  # Weak, brittle learning
    ))

    return episodes


def main():
    logger.info("=" * 80)
    logger.info("FULL META-LEARNING PIPELINE DEMONSTRATION")
    logger.info("=" * 80)

    # Load configuration
    logger.info("\n1. Loading configuration...")
    config = load_config("config/config.yaml")
    logger.info("   ✓ Configuration loaded")

    # Initialize pipeline
    logger.info("\n2. Initializing meta-learning pipeline...")
    pipeline = MetaLearningPipeline(
        config,
        device="mps",
        load_checkpoints=True  # Load Stage 1 checkpoint if available
    )
    logger.info("   ✓ Pipeline initialized (all 4 stages ready)")

    # Create demo episodes
    logger.info("\n3. Creating demo episodes...")
    episodes = create_demo_episodes()
    logger.info(f"   ✓ Created {len(episodes)} demo episodes")

    # Process each episode
    logger.info("\n4. Processing episodes through full pipeline...")
    logger.info("-" * 80)

    outputs = []
    for i, episode in enumerate(episodes, 1):
        logger.info(f"\nEpisode {i}/{len(episodes)}: {episode.episode_id}")
        logger.info(f"  Type: {episode.episode_type} | Domain: {episode.domain}")
        logger.info(f"  Task: {episode.task[:60]}...")

        output = pipeline.process_episode(episode)

        logger.info(f"  → Stage 1 (Detection): {'✓ Learning' if output.learning_detected else '✗ No learning'} (conf: {output.learning_confidence:.3f})")

        if output.extracted_pattern:
            logger.info(f"  → Stage 2 (Extraction): {output.extracted_pattern.pattern_type} pattern (conf: {output.extracted_pattern.confidence:.3f})")

        if output.stability_assessment:
            logger.info(f"  → Stage 3 (Stability): score={output.stability_assessment.stability_score:.3f}, class={output.stability_assessment.stability_class.name}")

        if output.consolidation_decision:
            logger.info(f"  → Stage 4 (Consolidation): {output.consolidation_decision.action.name} (conf: {output.consolidation_decision.confidence:.3f})")
            if output.consolidation_decision.reasoning:
                logger.info(f"       Reasoning: {output.consolidation_decision.reasoning}")

        logger.info(f"  Processing time: {output.processing_time:.3f}s")

        outputs.append(output)

    # Generate report
    logger.info("\n" + "=" * 80)
    logger.info("5. Generating consolidation report...")
    logger.info("=" * 80)

    report = pipeline.generate_consolidation_report(
        outputs,
        output_path=Path("logs/pipeline_demo_report.txt")
    )

    print("\n" + report)

    # Find consolidation candidates
    logger.info("\n6. Identifying consolidation candidates...")
    candidates = pipeline.get_consolidation_candidates(outputs)

    if candidates:
        logger.info(f"\n✓ Found {len(candidates)} patterns ready for consolidation:")
        for candidate in candidates:
            logger.info(f"  • {candidate.episode.episode_id}: {candidate.extracted_pattern.pattern_type}")
            logger.info(f"    Stability: {candidate.stability_assessment.stability_score:.3f}")
            logger.info(f"    Confidence: {candidate.consolidation_decision.confidence:.3f}")
    else:
        logger.info("\n  No patterns meet consolidation criteria yet")
        logger.info("  Recommendation: Gather more evidence or adjust thresholds")

    # Summary
    logger.info("\n" + "=" * 80)
    logger.info("DEMONSTRATION COMPLETE")
    logger.info("=" * 80)
    logger.info(f"\nProcessed {len(episodes)} episodes through 4-stage pipeline:")
    logger.info("  ✓ Stage 1: Learning Detection")
    logger.info("  ✓ Stage 2: Pattern Extraction")
    logger.info("  ✓ Stage 3: Stability Assessment")
    logger.info("  ✓ Stage 4: Consolidation Policy (GRPO)")
    logger.info(f"\nTotal candidates for consolidation: {len(candidates)}")
    logger.info("\nNext steps:")
    logger.info("  1. Train Stage 2-4 models with more data")
    logger.info("  2. Implement actual weight consolidation (LoRA)")
    logger.info("  3. Add Stage 5: Autonomous curriculum generation")
    logger.info("  4. Deploy for continuous learning")


if __name__ == "__main__":
    main()
