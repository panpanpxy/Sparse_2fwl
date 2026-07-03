import numpy as np

from src.utils.misc import predictions_to_df


def test_predictions_to_df_accepts_lightning_list_of_dicts():
    predictions = [
        {
            "protein_name": ["p1", "p1"],
            "coords": np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]),
            "confidence": np.array([[0.2], [0.8]]),
        }
    ]

    df = predictions_to_df(predictions)

    assert df[["protein_name", "x", "y", "z", "confidence_0"]].to_dict(
        "records"
    ) == [
        {
            "protein_name": "p1",
            "x": 1.0,
            "y": 2.0,
            "z": 3.0,
            "confidence_0": 0.2,
        },
        {
            "protein_name": "p1",
            "x": 4.0,
            "y": 5.0,
            "z": 6.0,
            "confidence_0": 0.8,
        },
    ]


def test_predictions_to_df_accepts_nested_list_of_dicts():
    predictions = [
        [
            {
                "protein_name": ["p1"],
                "coords": np.array([[1.0, 2.0, 3.0]]),
                "confidence": np.array([[0.2]]),
            }
        ]
    ]

    df = predictions_to_df(predictions)

    assert len(df) == 1
    assert df.loc[0, "protein_name"] == "p1"
    assert df.loc[0, "confidence_0"] == 0.2


def test_predictions_to_df_skips_mismatched_auxiliary_fields():
    predictions = [
        {
            "protein_name": ["p1", "p1", "p1", "p1"],
            "coords": np.array(
                [
                    [1.0, 2.0, 3.0],
                    [4.0, 5.0, 6.0],
                    [7.0, 8.0, 9.0],
                    [10.0, 11.0, 12.0],
                ]
            ),
            "confidence": np.array([[0.2], [0.8], [0.4], [0.6]]),
            "vn_initial_pos": np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]),
        }
    ]

    df = predictions_to_df(predictions)

    assert len(df) == 4
    assert {"x", "y", "z", "confidence_0"}.issubset(df.columns)
    assert "vn_initial_pos_0" not in df.columns
