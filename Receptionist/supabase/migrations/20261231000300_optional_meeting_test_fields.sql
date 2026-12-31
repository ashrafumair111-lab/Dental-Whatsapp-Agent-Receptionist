alter table public.whatsapp_call_forms
    add column "والد کا نام" text,
    add column "مستقل پتہ" text,
    add column "عارضی پتہ" text,
    add column "ملاقات کا مقصد" text;

create or replace function public.save_call_form(room_id text, version_no bigint, form jsonb)
returns void language sql security invoker set search_path = '' as $$
    insert into public.whatsapp_call_forms as current_form
        (call_id, revision, "نام", "فون", "ای میل", "علاج", "مسئلہ", "ڈاکٹر",
         "مطلوبہ تاریخ", "مطلوبہ وقت", "حالت", "پتہ", "والد کا نام", "مستقل پتہ",
         "عارضی پتہ", "ملاقات کا مقصد")
    values (room_id, version_no, form->>'name', form->>'phone', form->>'email',
            form->>'service', form->>'reason', form->>'doctor', form->>'date',
            form->>'time', form->>'status', nullif(btrim(form->>'address'), ''),
            nullif(btrim(form->>'father_name'), ''), nullif(btrim(form->>'permanent_address'), ''),
            nullif(btrim(form->>'temporary_address'), ''), nullif(btrim(form->>'meeting_purpose'), ''))
    on conflict (call_id) do update set
        revision = excluded.revision, "آخری ترمیم" = now(),
        "نام" = coalesce(excluded."نام", current_form."نام"),
        "فون" = excluded."فون", "ای میل" = excluded."ای میل",
        "علاج" = excluded."علاج", "مسئلہ" = excluded."مسئلہ", "ڈاکٹر" = excluded."ڈاکٹر",
        "مطلوبہ تاریخ" = excluded."مطلوبہ تاریخ", "مطلوبہ وقت" = excluded."مطلوبہ وقت",
        "حالت" = excluded."حالت", "پتہ" = coalesce(excluded."پتہ", current_form."پتہ"),
        "والد کا نام" = coalesce(excluded."والد کا نام", current_form."والد کا نام"),
        "مستقل پتہ" = coalesce(excluded."مستقل پتہ", current_form."مستقل پتہ"),
        "عارضی پتہ" = coalesce(excluded."عارضی پتہ", current_form."عارضی پتہ"),
        "ملاقات کا مقصد" = coalesce(excluded."ملاقات کا مقصد", current_form."ملاقات کا مقصد")
    where current_form.revision < excluded.revision;
$$;
