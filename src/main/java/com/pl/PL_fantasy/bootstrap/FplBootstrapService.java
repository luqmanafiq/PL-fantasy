package com.pl.PL_fantasy.bootstrap;

import com.pl.PL_fantasy.player.Player;
import com.pl.PL_fantasy.player.PlayerRepository;
import org.springframework.boot.CommandLineRunner;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Component;
import org.springframework.web.client.RestClient;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

@Component
public class FplBootstrapService implements CommandLineRunner {
    private static final String FPL_URL = "https://fantasy.premierleague.com/api/bootstrap-static/";

    private final PlayerRepository playerRepository;
    private final RestClient restClient;
    private final boolean autoImport;

    public FplBootstrapService(PlayerRepository playerRepository,
                              @Value("${app.bootstrap.auto-import:true}") boolean autoImport) {
        this.playerRepository = playerRepository;
        this.restClient = RestClient.create();
        this.autoImport = autoImport;
    }

    @Override
    public void run(String... args) {
        if (autoImport && playerRepository.count() == 0) {
            importPlayers();
        }
    }

    public int importPlayers() {
        Map<String, Object> payload = restClient.get().uri(FPL_URL).retrieve().body(Map.class);
        if (payload == null) {
            return 0;
        }

        List<Map<String, Object>> teams = castList(payload.get("teams"));
        List<Map<String, Object>> positions = castList(payload.get("element_types"));
        List<Map<String, Object>> elements = castList(payload.get("elements"));

        Map<Integer, String> teamMap = new HashMap<>();
        for (Map<String, Object> team : teams) {
            teamMap.put((Integer) team.get("id"), (String) team.get("name"));
        }

        Map<Integer, String> positionMap = new HashMap<>();
        for (Map<String, Object> position : positions) {
            positionMap.put((Integer) position.get("id"), (String) position.get("singular_name_short"));
        }

        List<Player> players = new ArrayList<>();
        for (Map<String, Object> element : elements) {
            Player player = new Player();
            player.setFplId((Integer) element.get("id"));
            player.setWebName((String) element.get("web_name"));
            player.setTeam(teamMap.get((Integer) element.get("team")));
            player.setPosition(positionMap.get((Integer) element.get("element_type")));
            player.setCost(asDouble(element.get("now_cost")) / 10.0);
            player.setTotalPoints(asInt(element.get("total_points")));
            player.setGoals(asInt(element.get("goals_scored")));
            player.setAssists(asInt(element.get("assists")));
            player.setCleanSheets(asInt(element.get("clean_sheets")));
            player.setMinutes(asInt(element.get("minutes")));
            player.setInfluence(asDouble(element.get("influence")));
            player.setCreativity(asDouble(element.get("creativity")));
            player.setThreat(asDouble(element.get("threat")));
            player.setIctIndex(asDouble(element.get("ict_index")));
            player.setForm(asDouble(element.get("form")));
            player.setPointsPerGame(asDouble(element.get("points_per_game")));
            player.setSelectedByPercent(asDouble(element.get("selected_by_percent")));
            players.add(player);
        }

        playerRepository.saveAll(players);
        return players.size();
    }

    @SuppressWarnings("unchecked")
    private List<Map<String, Object>> castList(Object value) {
        return value == null ? List.of() : (List<Map<String, Object>>) value;
    }

    private int asInt(Object value) {
        if (value == null) {
            return 0;
        }
        if (value instanceof Number number) {
            return number.intValue();
        }
        return (int) Double.parseDouble(value.toString());
    }

    private double asDouble(Object value) {
        if (value == null) {
            return 0.0;
        }
        if (value instanceof Number number) {
            return number.doubleValue();
        }
        return Double.parseDouble(value.toString());
    }
}
