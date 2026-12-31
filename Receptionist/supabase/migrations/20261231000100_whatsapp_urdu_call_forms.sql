create table public.whatsapp_call_forms (
    call_id text primary key,
    "نام" text,
    "فون" text,
    "ای میل" text,
    "علاج" text,
    "مسئلہ" text,
    "ڈاکٹر" text,
    "مطلوبہ تاریخ" text,
    "مطلوبہ وقت" text,
    "حالت" text not null default 'انکوائری',
    "آخری ترمیم" timestamptz not null default now(),
    revision bigint not null
);
alter table public.whatsapp_call_forms enable row level security;
revoke all on public.whatsapp_call_forms from public, anon, authenticated;
grant select, insert, update on public.whatsapp_call_forms to service_role;

-- A retry or slow earlier save cannot overwrite a newer snapshot.
create function public.save_call_form(room_id text, version_no bigint, form jsonb)
returns void language sql security invoker set search_path = '' as $$
    insert into public.whatsapp_call_forms as current_form
        (call_id, revision, "نام", "فون", "ای میل", "علاج", "مسئلہ", "ڈاکٹر",
         "مطلوبہ تاریخ", "مطلوبہ وقت", "حالت")
    values (room_id, version_no, form->>'name', form->>'phone', form->>'email',
            form->>'service', form->>'reason', form->>'doctor', form->>'date',
            form->>'time', form->>'status')
    on conflict (call_id) do update set
        revision = excluded.revision, "آخری ترمیم" = now(),
        "نام" = excluded."نام", "فون" = excluded."فون", "ای میل" = excluded."ای میل",
        "علاج" = excluded."علاج", "مسئلہ" = excluded."مسئلہ", "ڈاکٹر" = excluded."ڈاکٹر",
        "مطلوبہ تاریخ" = excluded."مطلوبہ تاریخ", "مطلوبہ وقت" = excluded."مطلوبہ وقت",
        "حالت" = excluded."حالت"
    where current_form.revision < excluded.revision;
$$;
revoke all on function public.save_call_form(text,bigint,jsonb) from public, anon, authenticated;
grant execute on function public.save_call_form(text,bigint,jsonb) to service_role;
