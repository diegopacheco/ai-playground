package com.github.diegopacheco.loanapp.features.versions;

import com.github.diegopacheco.loanapp.platform.AppLogger;
import java.util.Map;
import org.springframework.stereotype.Service;

@Service
public class VersionService {
    private static final AppLogger log = AppLogger.of(VersionService.class);
    private final ActiveVersionsRepository rows;

    VersionService(ActiveVersionsRepository rows) {
        this.rows = rows;
    }

    public ActiveVersions current() {
        ActiveVersionsRow row = rows.findById(ActiveVersionsRow.SINGLE_ROW)
                .orElseThrow(() -> new IllegalStateException("active_versions row is missing, schema.sql seeds it"));
        return new ActiveVersions(VersionCatalog.policy(row.policyVersion()), VersionCatalog.terms(row.termsVersion()));
    }

    public ActiveVersions switchTo(String policyVersion, String termsVersion) {
        ActiveVersions next = new ActiveVersions(VersionCatalog.policy(policyVersion), VersionCatalog.terms(termsVersion));
        ActiveVersions before = current();
        rows.save(new ActiveVersionsRow(ActiveVersionsRow.SINGLE_ROW, policyVersion, termsVersion));
        log.info("versions switched", Map.of("policyFrom", before.policy().version(), "policyTo", policyVersion,
                "termsFrom", before.terms().version(), "termsTo", termsVersion));
        return next;
    }
}
