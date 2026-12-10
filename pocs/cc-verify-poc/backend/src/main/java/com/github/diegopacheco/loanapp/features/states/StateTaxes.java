package com.github.diegopacheco.loanapp.features.states;

import com.github.diegopacheco.loanapp.platform.InvalidValue;
import java.math.BigDecimal;
import java.util.List;

public final class StateTaxes {
    private static final List<StateTax> ALL = List.of(
            new StateTax("AL", "Alabama", new BigDecimal("5.00")),
            new StateTax("AK", "Alaska", new BigDecimal("0.00")),
            new StateTax("AZ", "Arizona", new BigDecimal("2.50")),
            new StateTax("AR", "Arkansas", new BigDecimal("3.90")),
            new StateTax("CA", "California", new BigDecimal("6.00")),
            new StateTax("CO", "Colorado", new BigDecimal("4.40")),
            new StateTax("CT", "Connecticut", new BigDecimal("5.50")),
            new StateTax("DE", "Delaware", new BigDecimal("5.50")),
            new StateTax("DC", "District of Columbia", new BigDecimal("6.50")),
            new StateTax("FL", "Florida", new BigDecimal("0.00")),
            new StateTax("GA", "Georgia", new BigDecimal("5.39")),
            new StateTax("HI", "Hawaii", new BigDecimal("7.00")),
            new StateTax("ID", "Idaho", new BigDecimal("5.70")),
            new StateTax("IL", "Illinois", new BigDecimal("4.95")),
            new StateTax("IN", "Indiana", new BigDecimal("3.00")),
            new StateTax("IA", "Iowa", new BigDecimal("3.80")),
            new StateTax("KS", "Kansas", new BigDecimal("5.20")),
            new StateTax("KY", "Kentucky", new BigDecimal("4.00")),
            new StateTax("LA", "Louisiana", new BigDecimal("3.00")),
            new StateTax("ME", "Maine", new BigDecimal("6.75")),
            new StateTax("MD", "Maryland", new BigDecimal("4.75")),
            new StateTax("MA", "Massachusetts", new BigDecimal("5.00")),
            new StateTax("MI", "Michigan", new BigDecimal("4.25")),
            new StateTax("MN", "Minnesota", new BigDecimal("6.80")),
            new StateTax("MS", "Mississippi", new BigDecimal("4.40")),
            new StateTax("MO", "Missouri", new BigDecimal("4.70")),
            new StateTax("MT", "Montana", new BigDecimal("5.90")),
            new StateTax("NE", "Nebraska", new BigDecimal("5.20")),
            new StateTax("NV", "Nevada", new BigDecimal("0.00")),
            new StateTax("NH", "New Hampshire", new BigDecimal("0.00")),
            new StateTax("NJ", "New Jersey", new BigDecimal("5.50")),
            new StateTax("NM", "New Mexico", new BigDecimal("4.90")),
            new StateTax("NY", "New York", new BigDecimal("6.00")),
            new StateTax("NC", "North Carolina", new BigDecimal("4.25")),
            new StateTax("ND", "North Dakota", new BigDecimal("1.95")),
            new StateTax("OH", "Ohio", new BigDecimal("3.50")),
            new StateTax("OK", "Oklahoma", new BigDecimal("4.75")),
            new StateTax("OR", "Oregon", new BigDecimal("8.75")),
            new StateTax("PA", "Pennsylvania", new BigDecimal("3.07")),
            new StateTax("RI", "Rhode Island", new BigDecimal("4.75")),
            new StateTax("SC", "South Carolina", new BigDecimal("6.20")),
            new StateTax("SD", "South Dakota", new BigDecimal("0.00")),
            new StateTax("TN", "Tennessee", new BigDecimal("0.00")),
            new StateTax("TX", "Texas", new BigDecimal("0.00")),
            new StateTax("UT", "Utah", new BigDecimal("4.55")),
            new StateTax("VT", "Vermont", new BigDecimal("6.60")),
            new StateTax("VA", "Virginia", new BigDecimal("5.75")),
            new StateTax("WA", "Washington", new BigDecimal("0.00")),
            new StateTax("WV", "West Virginia", new BigDecimal("4.82")),
            new StateTax("WI", "Wisconsin", new BigDecimal("5.30")),
            new StateTax("WY", "Wyoming", new BigDecimal("0.00")));

    private StateTaxes() {
    }

    public static List<StateTax> all() {
        return ALL;
    }

    public static StateTax find(String code) {
        String wanted = code == null ? "" : code.strip().toUpperCase();
        return ALL.stream().filter(s -> s.code().equals(wanted)).findFirst()
                .orElseThrow(() -> new InvalidValue("state must be a US state code like CA or TX"));
    }
}
