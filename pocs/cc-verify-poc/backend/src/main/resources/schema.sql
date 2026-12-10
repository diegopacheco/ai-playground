create table if not exists loan_applications (
    id bigserial primary key,
    applicant_name varchar(120) not null,
    email varchar(200) not null,
    annual_income numeric(14, 2) not null,
    amount numeric(14, 2) not null,
    term_months int not null,
    monthly_payment numeric(14, 2) not null,
    status varchar(20) not null,
    reason varchar(300) not null,
    created_at timestamp with time zone not null,
    decided_at timestamp with time zone
);
