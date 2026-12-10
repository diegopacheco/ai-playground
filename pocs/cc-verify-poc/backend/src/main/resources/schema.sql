create table if not exists loan_applications (
    id bigserial primary key,
    row_version bigint not null,
    applicant_name varchar(120) not null,
    email varchar(200) not null,
    state char(2) not null,
    state_tax_percent numeric(5, 2) not null,
    annual_income numeric(14, 2) not null,
    co_borrower_name varchar(120),
    co_borrower_income numeric(14, 2),
    amount numeric(14, 2) not null,
    term_months int not null,
    credit_score int not null,
    monthly_debts numeric(14, 2) not null,
    years_employed int not null,
    policy_version varchar(10) not null,
    terms_version varchar(10) not null,
    annual_rate_percent numeric(5, 2) not null,
    monthly_payment numeric(14, 2) not null,
    net_monthly_income numeric(14, 2) not null,
    payment_share_percent numeric(7, 1) not null,
    debt_to_income_percent numeric(7, 1) not null,
    score int not null,
    status varchar(20) not null,
    reason varchar(300) not null,
    decided_by varchar(20),
    review_note varchar(300),
    created_at timestamp with time zone not null,
    decided_at timestamp with time zone
);

create table if not exists application_factors (
    application_id bigint not null references loan_applications (id),
    position int not null,
    name varchar(60) not null,
    points int not null,
    max_points int not null,
    detail varchar(300) not null,
    primary key (application_id, position)
);

create table if not exists active_versions (
    id int primary key,
    policy_version varchar(10) not null,
    terms_version varchar(10) not null
);

insert into active_versions (id, policy_version, terms_version) values (1, 'P1', 'T1') on conflict (id) do nothing;
