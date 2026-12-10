package com.github.diegopacheco.loanapp.features.applications;

import com.github.diegopacheco.loanapp.features.versions.VersionService;
import com.github.diegopacheco.loanapp.platform.AppLogger;
import com.github.diegopacheco.loanapp.platform.NotFound;
import java.time.Clock;
import java.util.List;
import java.util.Map;
import org.springframework.stereotype.Service;

@Service
public class LoanApplicationService {
    private static final AppLogger log = AppLogger.of(LoanApplicationService.class);
    private final LoanApplicationRepository applications;
    private final VersionService versions;
    private final Clock clock;

    LoanApplicationService(LoanApplicationRepository applications, VersionService versions, Clock clock) {
        this.applications = applications;
        this.versions = versions;
        this.clock = clock;
    }

    public ApplicationView submit(SubmitApplicationRequest request) {
        Applicant applicant = request.applicant();
        LoanCase loanCase = request.loanCase(versions.current());
        Decision decision = LoanPolicy.decide(loanCase);
        LoanApplication saved = applications.save(LoanApplication.of(applicant, loanCase, decision, clock.instant()));
        log.info("application submitted", Map.of("applicationId", saved.id(), "status", saved.status(),
                "score", saved.score(), "policy", saved.policyVersion(), "terms", saved.termsVersion()));
        return saved.view();
    }

    public ApplicationView approve(long id, ReviewRequest request) {
        return review(id, Status.APPROVED, request);
    }

    public ApplicationView reject(long id, ReviewRequest request) {
        return review(id, Status.REJECTED, request);
    }

    public List<ApplicationView> all() {
        return applications.findAllByOrderByIdDesc().stream().map(LoanApplication::view).toList();
    }

    public ApplicationView get(long id) {
        return find(id).view();
    }

    private ApplicationView review(long id, Status outcome, ReviewRequest request) {
        ReviewNote note = new ReviewNote(request == null ? null : request.reason());
        LoanApplication saved = applications.save(find(id).reviewed(outcome, note, clock.instant()));
        log.info("application reviewed", Map.of("applicationId", id, "status", outcome));
        return saved.view();
    }

    private LoanApplication find(long id) {
        return applications.findById(id).orElseThrow(() -> new NotFound("application " + id + " not found"));
    }
}
