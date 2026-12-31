alter table public.whatsapp_call_forms add column "پتہ" text;

create or replace function public.save_call_form(room_id text, version_no bigint, form jsonb)
returns void language sql security invoker set search_path = '' as $$
    insert into public.whatsapp_call_forms as current_form
        (call_id, revision, "نام", "فون", "ای میل", "علاج", "مسئلہ", "ڈاکٹر",
         "مطلوبہ تاریخ", "مطلوبہ وقت", "حالت", "پتہ")
    values (room_id, version_no, form->>'name', form->>'phone', form->>'email',
            form->>'service', form->>'reason', form->>'doctor', form->>'date',
            form->>'time', form->>'status', nullif(btrim(form->>'address'), ''))
    on conflict (call_id) do update set
        revision = excluded.revision, "آخری ترمیم" = now(),
        "نام" = excluded."نام", "فون" = excluded."فون", "ای میل" = excluded."ای میل",
        "علاج" = excluded."علاج", "مسئلہ" = excluded."مسئلہ", "ڈاکٹر" = excluded."ڈاکٹر",
        "مطلوبہ تاریخ" = excluded."مطلوبہ تاریخ", "مطلوبہ وقت" = excluded."مطلوبہ وقت",
        "حالت" = excluded."حالت", "پتہ" = coalesce(excluded."پتہ", current_form."پتہ")
    where current_form.revision < excluded.revision;
$$;
