package com.github.diegopacheco.loanapp.features.applications;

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
    private final Clock clock;

    LoanApplicationService(LoanApplicationRepository applications, Clock clock) {
        this.applications = applications;
        this.clock = clock;
    }

    public ApplicationView submit(SubmitApplicationRequest request) {
        Applicant applicant = request.applicant();
        LoanTerms terms = request.terms();
        Decision decision = LoanPolicy.decide(terms);
        LoanApplication saved = applications.save(LoanApplication.of(applicant, terms, decision, clock.instant()));
        log.info("application submitted", Map.of("applicationId", saved.id(), "status", saved.status()));
        return saved.view();
    }

    public ApplicationView approve(long id) {
        return review(id, Status.APPROVED, "approved by a reviewer");
    }

    public ApplicationView reject(long id) {
        return review(id, Status.REJECTED, "rejected by a reviewer");
    }

    public List<ApplicationView> all() {
        return applications.findAllByOrderByIdDesc().stream().map(LoanApplication::view).toList();
    }

    public ApplicationView get(long id) {
        return find(id).view();
    }

    private ApplicationView review(long id, Status outcome, String why) {
        LoanApplication saved = applications.save(find(id).reviewed(outcome, why, clock.instant()));
        log.info("application reviewed", Map.of("applicationId", id, "status", outcome));
        return saved.view();
    }

    private LoanApplication find(long id) {
        return applications.findById(id).orElseThrow(() -> new NotFound("application " + id + " not found"));
    }
}
