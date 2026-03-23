"""Main entry point: runs all steps of the fairness audit."""

from loguru import logger

from assignment3.data import load_adult_dataset, preprocess, get_train_test_split
from assignment3.model import train_baseline, evaluate_model
from assignment3.audit import run_audit, print_audit_report


def main():
    """Run the full fairness audit pipeline."""
    logger.info("=" * 60)
    logger.info("CIS 6930 Assignment 3 - Fairness Audit")
    logger.info("=" * 60)

    # Load and preprocess data
    df = load_adult_dataset()
    X, y, protected = preprocess(df)
    X_train, X_test, y_train, y_test, prot_train, prot_test = get_train_test_split(
        X, y, protected
    )

    # Train baseline model
    logger.info("\n--- Training Baseline Model ---")
    model = train_baseline(X_train, y_train)
    metrics = evaluate_model(model, X_test, y_test)

    logger.info("Model Performance:")
    for name, value in metrics.items():
        logger.info(f"  {name}: {value:.4f}")

    # Run fairness audit
    logger.info("\n--- Fairness Audit ---")
    y_pred = model.predict(X_test)
    results = run_audit(y_test, y_pred, prot_test)
    print_audit_report(results)


if __name__ == "__main__":
    main()
