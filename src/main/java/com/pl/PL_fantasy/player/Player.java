package com.pl.PL_fantasy.player;

import jakarta.persistence.Entity;
import jakarta.persistence.Id;
import jakarta.persistence.Table;

@Entity
@Table(name = "players")
public class Player {

    @Id
    private Integer fplId;
    private String webName;
    private String team;
    private String position;
    private Double cost;
    private Integer totalPoints;
    private Integer goals;
    private Integer assists;
    private Integer cleanSheets;
    private Integer minutes;
    private Double influence;
    private Double creativity;
    private Double threat;
    private Double ictIndex;
    private Double form;
    private Double pointsPerGame;
    private Double selectedByPercent;

    public Integer getFplId() {
        return fplId;
    }

    public void setFplId(Integer fplId) {
        this.fplId = fplId;
    }

    public String getWebName() {
        return webName;
    }

    public void setWebName(String webName) {
        this.webName = webName;
    }

    public String getTeam() {
        return team;
    }

    public void setTeam(String team) {
        this.team = team;
    }

    public String getPosition() {
        return position;
    }

    public void setPosition(String position) {
        this.position = position;
    }

    public Double getCost() {
        return cost;
    }

    public void setCost(Double cost) {
        this.cost = cost;
    }

    public Integer getTotalPoints() {
        return totalPoints;
    }

    public void setTotalPoints(Integer totalPoints) {
        this.totalPoints = totalPoints;
    }

    public Integer getGoals() {
        return goals;
    }

    public void setGoals(Integer goals) {
        this.goals = goals;
    }

    public Integer getAssists() {
        return assists;
    }

    public void setAssists(Integer assists) {
        this.assists = assists;
    }

    public Integer getCleanSheets() {
        return cleanSheets;
    }

    public void setCleanSheets(Integer cleanSheets) {
        this.cleanSheets = cleanSheets;
    }

    public Integer getMinutes() {
        return minutes;
    }

    public void setMinutes(Integer minutes) {
        this.minutes = minutes;
    }

    public Double getInfluence() {
        return influence;
    }

    public void setInfluence(Double influence) {
        this.influence = influence;
    }

    public Double getCreativity() {
        return creativity;
    }

    public void setCreativity(Double creativity) {
        this.creativity = creativity;
    }

    public Double getThreat() {
        return threat;
    }

    public void setThreat(Double threat) {
        this.threat = threat;
    }

    public Double getIctIndex() {
        return ictIndex;
    }

    public void setIctIndex(Double ictIndex) {
        this.ictIndex = ictIndex;
    }

    public Double getForm() {
        return form;
    }

    public void setForm(Double form) {
        this.form = form;
    }

    public Double getPointsPerGame() {
        return pointsPerGame;
    }

    public void setPointsPerGame(Double pointsPerGame) {
        this.pointsPerGame = pointsPerGame;
    }

    public Double getSelectedByPercent() {
        return selectedByPercent;
    }

    public void setSelectedByPercent(Double selectedByPercent) {
        this.selectedByPercent = selectedByPercent;
    }
}
