-- One row per real order (test orders removed).
select
    o.id as order_id,
    o.customer_id,
    cast(o.order_date as date) as order_date,
    o.status,
    o.shipping_cost
from raw.orders as o
where o.status <> 'test'
