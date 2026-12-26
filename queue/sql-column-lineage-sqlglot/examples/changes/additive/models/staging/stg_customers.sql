-- PR: "expose the email domain for B2B segmentation"
select
    c.id as customer_id,
    c.first_name || ' ' || c.last_name as full_name,
    lower(trim(c.email)) as email,
    split_part(lower(trim(c.email)), '@', 2) as email_domain,
    upper(c.country_code) as country_code,
    cast(c.created_at as date) as signup_date
from raw.customers as c
