"""Batch feature contracts for both supported transaction shapes."""

from unittest.mock import patch

import networkx as nx

from dubchain.ml.features.pipeline import FeatureConfig, FeaturePipeline
from dubchain.ml.universal import UniversalTransaction, ChainType, TokenType


def test_large_graph_budget_is_explicit_and_avoids_global_algorithms():
    pipeline = FeaturePipeline(FeatureConfig(max_global_graph_nodes=4))
    transactions = [
        UniversalTransaction(
            tx_hash=str(i),
            from_address=str(i),
            to_address=str(i + 1),
            value=i + 1,
            token_type=TokenType.NATIVE,
            chain_type=ChainType.ETHEREUM,
            timestamp=0,
        )
        for i in range(10)
    ]
    with patch.object(
        nx, "betweenness_centrality", side_effect=AssertionError("over budget")
    ):
        result = pipeline.extract_all_features(transactions)
    assert len(result["network"]) == len(transactions)
    assert result["network"][0].degree == 1
    assert all(not feature.global_metrics_available for feature in result["network"])
    assert all(not feature.global_metrics_available for feature in result["graph"])
    assert result["graph"][1].triangle_count == 0
    assert result["statistical"].mean == 5.5


def test_small_graph_global_metrics_computed_once():
    pipeline = FeaturePipeline(FeatureConfig(enable_graph_features=False))
    transactions = [
        UniversalTransaction(
            tx_hash=str(i),
            from_address=str(i),
            to_address=str(i + 1),
            value=1,
            token_type=TokenType.NATIVE,
            chain_type=ChainType.ETHEREUM,
            timestamp=0,
        )
        for i in range(4)
    ]
    with patch.object(
        nx, "betweenness_centrality", wraps=nx.betweenness_centrality
    ) as calculate:
        result = pipeline.extract_all_features(transactions)
    calculate.assert_called_once()
    assert all(feature.global_metrics_available for feature in result["network"])
    assert result["network"][1].betweenness_centrality > 0
