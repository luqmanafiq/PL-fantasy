package com.pl.PL_fantasy.predictor;

import com.pl.PL_fantasy.player.Player;
import com.pl.PL_fantasy.player.PlayerRepository;
import org.springframework.cache.annotation.Cacheable;
import org.springframework.stereotype.Service;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

@Service
public class PredictionService {
    private final PlayerRepository playerRepository;

    public PredictionService(PlayerRepository playerRepository) {
        this.playerRepository = playerRepository;
    }

    @Cacheable(cacheNames = "predictions", key = "#gameweek")
    public List<PredictionResult> predictAll(int gameweek) {
        return playerRepository.findAll()
                .stream()
                .map(player -> toPrediction(player, gameweek))
                .sorted(Comparator.comparing(PredictionResult::predictedPoints).reversed())
                .toList();
    }

    @Cacheable(cacheNames = "squads", key = "#budget + '-' + #gameweek")
    public SquadRecommendation recommendSquad(double budget, int gameweek) {
        List<PredictionResult> predictions = predictAll(gameweek);
        Map<String, Integer> limits = Map.of("GKP", 2, "DEF", 5, "MID", 5, "FWD", 3);
        Map<String, Integer> selected = new HashMap<>();
        List<PredictionResult> picks = new ArrayList<>();
        double spent = 0.0;

        for (PredictionResult candidate : predictions.stream().sorted(
                Comparator.comparing(PredictionResult::valueScore).reversed()).toList()) {
            int current = selected.getOrDefault(candidate.position(), 0);
            if (current >= limits.getOrDefault(candidate.position(), 0)) {
                continue;
            }
            if (spent + candidate.cost() > budget) {
                continue;
            }
            picks.add(candidate);
            spent += candidate.cost();
            selected.put(candidate.position(), current + 1);
            if (picks.size() == 15) {
                break;
            }
        }

        double totalPredicted = picks.stream().mapToDouble(PredictionResult::predictedPoints).sum();
        return new SquadRecommendation(spent, totalPredicted, picks);
    }

    private PredictionResult toPrediction(Player player, int gameweek) {
        double form = safe(player.getForm());
        double ppg = safe(player.getPointsPerGame());
        double ict = safe(player.getIctIndex());
        double threat = safe(player.getThreat());
        double creativity = safe(player.getCreativity());
        double influence = safe(player.getInfluence());
        double minutes = safe(player.getMinutes());

        double minutesFactor = Math.min(minutes / 90.0, 1.0);
        double seasonDrift = 1 + (gameweek * 0.01);
        double projected = (form * 0.35 + ppg * 0.4 + ict * 0.01 + threat * 0.004 + creativity * 0.003 + influence * 0.002)
                * minutesFactor * seasonDrift;
        double value = projected / Math.max(4.0, safe(player.getCost()));

        return new PredictionResult(
                player.getFplId(),
                player.getWebName(),
                player.getTeam(),
                player.getPosition(),
                safe(player.getCost()),
                round(projected),
                round(value)
        );
    }

    private double safe(Number value) {
        return value == null ? 0.0 : value.doubleValue();
    }

    private double round(double value) {
        return Math.round(value * 100.0) / 100.0;
    }
}
