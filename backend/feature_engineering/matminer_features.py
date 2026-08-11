import os
import pandas as pd
from matminer.featurizers.composition import ElementProperty
from pymatgen.core import Composition


def generate_matminer_features(input_csv, output_csv):

    print("Loading DS-1 dataset...")

    df = pd.read_csv(input_csv)

    print("Dataset shape:", df.shape)

    # Convert formula → pymatgen Composition
    print("Converting formulas to compositions...")

    df["composition"] = df["formula"].apply(
        lambda x: Composition(str(x))
    )

    # Create Magpie featurizer
    print("Creating Magpie featurizer...")

    featurizer = ElementProperty.from_preset("magpie")

    # Generate 132 Magpie features
    print("Generating 132 Matminer features...")

    df = featurizer.featurize_dataframe(
        df,
        col_id="composition",
        ignore_errors=True
    )

    # Create output directory if it doesn't exist
    os.makedirs(
        os.path.dirname(output_csv),
        exist_ok=True
    )

    # Save dataset
    df.to_csv(
        output_csv,
        index=False
    )

    print("\n================================")
    print("Matminer Feature Generation DONE!")
    print("================================")

    print("Original rows:", len(df))
    print(
        "Generated Magpie features:",
        len(featurizer.feature_labels())
    )

    print("Final dataset shape:", df.shape)

    print("Saved to:")
    print(output_csv)


if __name__ == "__main__":

    input_file = (
        "data/raw/DS1_material_properties_5500.csv"
    )

    output_file = (
        "data/processed/"
        "DS1_matminer_features.csv"
    )

    generate_matminer_features(
        input_file,
        output_file
    )