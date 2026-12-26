-- Payments arrive in cents; convert to EUR.
select
    p.id as payment_id,
    p.order_id,
    p.method as payment_method,
    p.amount_cents / 100.0 as amount,
    p.paid_at
from raw.payments as p
