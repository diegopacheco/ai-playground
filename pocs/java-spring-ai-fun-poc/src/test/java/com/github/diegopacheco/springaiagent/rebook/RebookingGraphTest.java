package com.github.diegopacheco.springaiagent.rebook;

import java.time.LocalTime;

import org.junit.jupiter.api.Test;

import org.springframework.ai.agent.Agent;
import org.springframework.ai.agent.test.ScriptedChatModel;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

class RebookingGraphTest {

    @Test
    void triageTurnsTheMessageIntoADisruptionThenTheEarliestArrivalAcrossAllSearchesWins() {
        ScriptedChatModel model = new ScriptedChatModel()
                .reply("{\"flight\":\"AF1234\",\"destination\":\"Montreal\",\"arriveBy\":\"23:59:00\"}");
        Agent<String, Rebooking> agent = RebookingGraph.agent(model, TravelCatalog.standard());

        Rebooking rebooking = agent.result("AF1234 to Montreal is cancelled, I must land before midnight").output();

        assertThat(rebooking.disruption()).isEqualTo(new Disruption("AF1234", "Montreal", LocalTime.of(23, 59)));
        assertThat(rebooking.best().carrier()).isEqualTo("Air Canada");
        assertThat(rebooking.alternatives()).extracting(Option::mode).containsExactly(Mode.FLIGHTS, Mode.RAIL);
        assertThat(model.getPrompts()).hasSize(1);
        assertThat(model.lastPrompt().getUserMessage().getText()).startsWith("AF1234 to Montreal is cancelled");
    }

    @Test
    void failsWithNoRebookingFoundWhenNoSearchReachesTheCityInTime() {
        ScriptedChatModel model = new ScriptedChatModel()
                .reply("{\"flight\":\"AF9\",\"destination\":\"Montreal\",\"arriveBy\":\"20:00:00\"}");
        Agent<String, Rebooking> agent = RebookingGraph.agent(model, TravelCatalog.standard());

        assertThatThrownBy(() -> agent.result("AF9 cancelled, land by 8pm").output())
                .satisfies(e -> assertThat(rootCause(e)).isInstanceOf(NoRebookingFound.class)
                        .hasMessage("No option reaches Montreal by 20:00"));
    }

    private static Throwable rootCause(Throwable e) {
        Throwable current = e;
        while (!(current instanceof NoRebookingFound) && current.getCause() != null) {
            current = current.getCause();
        }
        return current;
    }
}
