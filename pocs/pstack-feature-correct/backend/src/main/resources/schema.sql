create table if not exists books (
    id bigserial primary key,
    isbn varchar(13) not null unique,
    title varchar(200) not null,
    author varchar(200) not null
);

create table if not exists members (
    id bigserial primary key,
    name varchar(200) not null,
    email varchar(320) not null unique
);

create table if not exists loans (
    id bigserial primary key,
    book_id bigint not null references books(id),
    member_id bigint not null references members(id),
    loaned_at timestamptz not null,
    due_at timestamptz not null,
    returned_at timestamptz
);

create unique index if not exists loans_one_active_per_book on loans(book_id) where returned_at is null;
