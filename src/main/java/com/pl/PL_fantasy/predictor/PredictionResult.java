package com.pl.PL_fantasy.predictor;

public record PredictionResult(
        Integer fplId,
        String player,
        String team,
        String position,
        Double cost,
        Double predictedPoints,
        Double valueScore
) {
}
