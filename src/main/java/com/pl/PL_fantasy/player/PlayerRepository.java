package com.pl.PL_fantasy.player;

import org.springframework.data.jpa.repository.JpaRepository;

import java.util.List;

public interface PlayerRepository extends JpaRepository<Player, Integer> {
    List<Player> findByPosition(String position);

    List<Player> findByTeam(String team);

    List<Player> findByWebNameContainingIgnoreCase(String name);
}
