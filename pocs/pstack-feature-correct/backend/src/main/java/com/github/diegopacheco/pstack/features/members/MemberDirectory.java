package com.github.diegopacheco.pstack.features.members;

import com.github.diegopacheco.pstack.platform.AppLogger;
import com.github.diegopacheco.pstack.platform.NotFound;
import java.util.List;
import java.util.Map;
import org.springframework.stereotype.Service;

@Service
public class MemberDirectory {
    private static final AppLogger log = AppLogger.of(MemberDirectory.class);
    private final MemberRepository repository;

    MemberDirectory(MemberRepository repository) {
        this.repository = repository;
    }

    public MemberView join(NewMember member) {
        Member saved = repository.save(new Member(null, member.name(), member.email().value()));
        log.info("member joined", Map.of("memberId", saved.id()));
        return saved.view();
    }

    public List<MemberView> all() {
        return repository.findAll().stream().map(Member::view).toList();
    }

    public MemberView get(long id) {
        return repository.findById(id).map(Member::view).orElseThrow(() -> new NotFound("member " + id + " not found"));
    }

    public boolean exists(long id) {
        return repository.existsById(id);
    }
}
