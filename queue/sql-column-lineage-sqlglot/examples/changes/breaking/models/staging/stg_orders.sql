-- PR: "rename shipping_cost to shipping_fee and drop status (moved to order_events)"
select
    o.id as order_id,
    o.customer_id,
    cast(o.order_date as date) as order_date,
    o.shipping_cost as shipping_fee
from raw.orders as o
where o.status <> 'test'
