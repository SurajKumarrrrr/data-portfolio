select
    p.order_id,
    sum(p.amount) as amount_paid,
    count(distinct p.payment_method) as payment_method_count
from stg_payments as p
group by p.order_id
