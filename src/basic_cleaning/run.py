#!/usr/bin/env python
"""Download a W&B artifact, perform basic cleaning, and log the result."""

import argparse
import logging

import pandas as pd
import wandb


logging.basicConfig(level=logging.INFO, format="%(asctime)-15s %(message)s")
logger = logging.getLogger()


def go(args):
    """
    Clean the data and upload the result to W&B.
    Download the input artifact, remove properties from outside the price range
    and geographic boundaries, convert last_review to datetime, and save the 
    cleaned dataset as a new artifact.

    Args:
        args: Command-line arguments containing
        input_artifact (str): Input W&B dataset artifact.
        output_artifact (str): Name of the output artifact.
        output_type (str): Type of the output artifact.
        output_description (str): Description of the output artifact.
        min_price (float): Minimum acceptable rental price.
        max_price (float): Maximum acceptable rental price.
    """
    run = wandb.init(job_type="basic_cleaning")
    run.config.update(vars(args))

    # Download input artifacst. This will also log that this script is using this
    # particular version of the artifact.
    artifact_local_path = run.use_artifact(args.input_artifact).file()


    # Load the dataset
    logger.info("Loading dataset")
    df = pd.read_csv(artifact_local_path)

    logger.info(f"Original dataset shape: {df.shape}")

    # Filter rental prices
    df = df[
        df["price"].between(
            args.min_price,
            args.max_price,
            inclusive="both"
        )
    ].copy()

    logger.info(f"Dataset shape after price filtering: {df.shape}")

    # Convert last_review to datetime
    df["last_review"] = pd.to_datetime(
        df["last_review"],
        errors="coerce"
    )

    # Preserve missing values for later preprocessing

    # Save cleaned dataset
    idx = df['longitude'].between(-74.25, -73.50) & df['latitude'].between(40.5, 41.2)
    df = df[idx].copy()
    
    df.to_csv("clean_sample.csv", index=False)

    logger.info("Cleaned dataset saved")

    # Create output artifact
    artifact = wandb.Artifact(
        name=args.output_artifact,
        type=args.output_type,
        description=args.output_description,
    )

    artifact.add_file("clean_sample.csv")

    # Upload cleaned dataset
    run.log_artifact(artifact)

    logger.info("Cleaned dataset uploaded to W&B")

    run.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Perform basic data cleaning")

    parser.add_argument(
        "--input_artifact",
        type=str,
        help="Name and version of the input W&B artifact",
        required=True,
    )

    parser.add_argument(
        "--output_artifact",
        type=str,
        help="Name of the cleaned output artifact",
        required=True,
    )

    parser.add_argument(
        "--output_type",
        type=str,
        help="Type of the output W&B artifact",
        required=True,
    )

    parser.add_argument(
        "--output_description",
        type=str,
        help="Description of the cleaned dataset",
        required=True,
    )

    parser.add_argument(
        "--min_price",
        type=float,
        help="Minimum rental price to retain",
        required=True,
    )

    parser.add_argument(
        "--max_price",
        type=float,
        help="Maximum rental price to retain",
        required=True,
    )

    args = parser.parse_args()
    go(args)