package com.github.diegopacheco.pstack.features.loans;

import com.github.diegopacheco.pstack.features.books.BookCatalog;
import com.github.diegopacheco.pstack.features.members.MemberDirectory;
import com.github.diegopacheco.pstack.platform.AppLogger;
import com.github.diegopacheco.pstack.platform.NotFound;
import com.github.diegopacheco.pstack.platform.Rejected;
import java.time.Clock;
import java.time.Instant;
import java.util.List;
import java.util.Map;
import org.springframework.stereotype.Service;

@Service
public class LoanService {
    private static final AppLogger log = AppLogger.of(LoanService.class);
    private final LoanRepository loans;
    private final BookCatalog books;
    private final MemberDirectory members;
    private final Clock clock;

    LoanService(LoanRepository loans, BookCatalog books, MemberDirectory members, Clock clock) {
        this.loans = loans;
        this.books = books;
        this.members = members;
        this.clock = clock;
    }

    public LoanView lend(long bookId, long memberId) {
        if (!books.exists(bookId)) {
            throw new NotFound("book " + bookId + " not found");
        }
        if (!members.exists(memberId)) {
            throw new NotFound("member " + memberId + " not found");
        }
        LoanDecision decision = LoanPolicy.decide(
                loans.countByMemberIdAndReturnedAtIsNull(memberId),
                loans.existsByBookIdAndReturnedAtIsNull(bookId));
        return switch (decision) {
            case LoanDecision.Approved approved -> {
                Instant now = clock.instant();
                Loan saved = loans.save(new Loan(null, bookId, memberId, now, LoanPolicy.dueAt(now), null));
                log.info("loan created", Map.of("loanId", saved.id(), "bookId", bookId, "memberId", memberId));
                yield saved.view();
            }
            case LoanDecision.Rejected rejected -> throw new Rejected(rejected.reason());
        };
    }

    public LoanView giveBack(long loanId) {
        Loan loan = loans.findById(loanId).orElseThrow(() -> new NotFound("loan " + loanId + " not found"));
        if (!loan.active()) {
            throw new Rejected("loan " + loanId + " was already returned");
        }
        Loan saved = loans.save(loan.returned(clock.instant()));
        log.info("loan returned", Map.of("loanId", loanId));
        return saved.view();
    }

    public List<LoanView> all() {
        return loans.findAll().stream().map(Loan::view).toList();
    }
}
