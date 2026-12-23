# Передать знания от учителя нескольким ученикам

[К поиску](../../find-by-question.md) · [К теме](README.md) · [К тетради](../../by-workbook.md#wb-5)

**Как узнать задачу** — учитель ученик данные; состояние каждого объекта.

**Дано / найти** — Пять тем: class, object, inheritance, polymorphism, encapsulation. Оба ученика получают тему 2, второй также тему 0. Результат: передать знания от учителя нескольким ученикам.

**Быстрое решение** — Объект данных отвечает за индекс, учитель за рассылку, у каждого ученика собственный список знаний.

**Что заменить в билете** — Замените начальные данные экземпляров и последовательность вызовов в конце программы.

## Условие и источник

`WB05-E02-LESSON` · № 5, пример 1.2.1 ООП. Методичка: с. 5–6. IPYNB: яч. 5-7; ячейка → In: 7→15.

Пять тем: class, object, inheritance, polymorphism, encapsulation. Оба ученика получают тему 2, второй также тему 0.

## Пошаговое решение

Проверьте, где хранится состояние каждого экземпляра.

Объект данных отвечает за индекс, учитель за рассылку, у каждого ученика собственный список знаний.

Первая коллекция содержит inheritance; вторая — inheritance и class.

## Полный код Python

```python
class Data:
    def __init__(self,topics):
        self.topics = list(topics)
    def __getitem__(self,i):
        return self.topics[i]
class Pupil:
    def __init__(self):
        self.knowledge = []
    def take(self,topic):
        self.knowledge.append(topic)
class Teacher:
    def teach(self,topic,*group):
        for pupil in group:
            pupil.take(topic)
topics = Data(["class","object","inheritance","polymorphism","encapsulation"])
a,b = Pupil(),Pupil()
teacher = Teacher()
teacher.teach(topics[2],a,b)
teacher.teach(topics[0],b)
print(a.knowledge,b.knowledge)
assert a.knowledge is not b.knowledge
```

## Результат и независимая проверка

Первая коллекция содержит inheritance; вторая — inheritance и class.

Вывод контрольного запуска:

```text
['inheritance'] ['inheritance', 'class']
```

Способ проверки: **Выполнено заново**.

## Если в билете изменят условие

**Авторский вариант.** Что изменится, если дать тему 1 только первому?

<details><summary>Проверить ответ</summary>

Его список дополнится object, список второго сохранится.

</details>

## Что сказать преподавателю

Объект данных отвечает за индекс, учитель за рассылку, у каждого ученика собственный список знаний. Первая коллекция содержит inheritance; вторая — inheritance и class.

## Типичные ошибки

Список как атрибут класса сделал бы знания общими для всех учеников.

## Похожие задачи

[Переопределить операцию в подклассе](../../topics/classes/wb05-e01-inherit.md) · [Смоделировать два игровых объекта со здоровьем](../../topics/classes/wb05-e03-units.md)
