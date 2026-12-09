package com.github.diegopacheco.modelgraph.tagline;

import org.junit.jupiter.api.Test;

import static org.assertj.core.api.Assertions.assertThat;

class TaglineRulesTest {

    private static final Brief BRIEF = new Brief("Lumen", "night owls");

    private static Verdict check(String text) {
        return TaglineRules.check(new Draft(BRIEF, text, 1));
    }

    @Test
    void shortHonestTaglinePassesSoItCanGoToAHuman() {
        assertThat(check("Light that follows you after midnight").passed()).isTrue();
    }

    @Test
    void taglineOverTheWordLimitIsRejectedWithTheCount() {
        assertThat(check("one two three four five six seven eight nine ten eleven").problems())
                .containsExactly("it has 11 words, the limit is 10");
    }

    @Test
    void marketingHypeWordsAreRejectedEvenInUpperCase() {
        assertThat(check("The BEST lamp, guaranteed").problems())
                .containsExactly("it uses the banned word 'best'", "it uses the banned word 'guaranteed'");
    }

    @Test
    void bannedWordInsideAnotherWordIsNotAFalsePositive() {
        assertThat(check("Bestow calm on your desk").passed()).isTrue();
    }

    @Test
    void emptyReplyFromTheModelIsRejected() {
        assertThat(check("   ").problems()).containsExactly("the tagline is empty");
    }
}
